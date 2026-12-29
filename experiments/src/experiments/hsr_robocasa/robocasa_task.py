"""
What the HSR's RoboCasa tasks share: the kitchen RoboCasa composes for a task, the HSR
standing at the fixture it works at, and the task performed in MuJoCo.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from enum import StrEnum

from typing_extensions import Any

import mujoco
import numpy as np

from coraplex.demonstrations import RobotDemonstration
from coraplex.plans.context_extensions import RobotAccess
from coraplex.plans.executors import PhysicallySimulatedPlanExecutor, PlanExecutor
from coraplex.plans.plan_transformation import PlanTransformation
from coraplex.robot_plans.plan_transformations import LetContactCarryTheBodies
from cramph.context import ContextExtension
from krrood.patterns.classproperty import classproperty
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.robocasa_dataset.layout import RoboCasaLayout
from semantic_digital_twin.adapters.robocasa_dataset.loader import (
    RoboCasaDatasetLoader,
    RoboCasaTask,
)
from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.robots.hsrb import HSRB, HSRBJoint
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.specifications.worlds import WorldSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.fixture_mechanisms import (
    ElectricKettleLidRelease,
    FixtureMechanism,
)
from experiments.hsr_robocasa.observed_simulation import (
    ObservedMujocoSim,
    SimulationStepObserver,
)
from experiments.hsr_robocasa.simulation_view import (
    RobotFollowingVideo,
    SimulationView,
)
from experiments.hsr_robocasa.success_condition import (
    HandContacts,
    RoboCasaRunRecorder,
    RoboCasaStepReading,
    RoboCasaSuccessCondition,
)
from experiments.robocasa_benchmark.robots import HSRRoboCasaRobot, RoboCasaRobot

with robocasa_version_assertions_relaxed():
    from robocasa.models.fixtures import FixtureType
    from robocasa.models.fixtures.electric_kettle import ElectricKettle
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

# %% what RoboCasa names


class FixtureReference(StrEnum):
    """
    The fixtures RoboCasa's tasks refer to, by the names the tasks give them.
    """

    COUNTER = "counter"
    """
    The counter the task's object starts on or is set down on.
    """

    SINK = "sink"
    """
    The sink the object is set down in or taken from.
    """

    DRAWER = "drawer"
    """
    The drawer the task opens, closes, or takes an object from or puts one in.
    """

    STOVE = "stove"
    """
    The stove the task puts an object on or takes one from.
    """


class TaskObject(StrEnum):
    """
    The objects RoboCasa adds for a task, by the names of their root bodies.
    """

    OBJECT = "obj_main"
    """
    The object the task moves.
    """

    CONTAINER = "container_main"
    """
    The container the object is set down in or on, or taken from.
    """

    BREAD = "bread_main"
    """
    The slice of bread the cheese is set down on.
    """

    CHEESE = "cheese_main"
    """
    The wedge of cheese set down on the bread.
    """

    DESSERT = "dessert_main"
    """
    The sweet packed beside the cooked food.
    """

    COOKED_FOOD = "cooked_food_main"
    """
    The food that is packed already.
    """

    COOKED_FOOD_CONTAINER = "cooked_food_container_main"
    """
    The open box the cooked food is packed in.
    """


# %% a RoboCasa task, performed by the HSR


@dataclass(kw_only=True)
class ExtentAlongDirection:
    """
    How far a body reaches along a direction, measured from the kitchen's origin.
    """

    nearest: float
    """
    Where the body begins, going along the direction.
    """

    farthest: float
    """
    Where the body ends, going along the direction.
    """

    def distance_to(self, *, coordinate: float) -> float:
        """
        :param coordinate: A place along the direction, measured from the kitchen's
            origin.
        :return: How far ``coordinate`` is from the body, 0 if the body spans it.
        """
        return max(self.nearest - coordinate, coordinate - self.farthest, 0.0)


@dataclass(kw_only=True)
class HSRRoboCasaTask(RobotDemonstration, ABC):
    """
    One of RoboCasa's kitchen tasks, performed by the HSR in MuJoCo, facing the fixture
    it works at the way RoboCasa faces its own robot. Each task is a subclass named after the
    RoboCasa task it performs.
    """

    used_robot: type[AbstractRobot] = HSRB

    ros_node_name: str = "hsr_robocasa"

    executor_type: type[PlanExecutor] = PhysicallySimulatedPlanExecutor

    plan_adaptations: list[PlanTransformation] | None = field(
        default_factory=lambda: [LetContactCarryTheBodies()]
    )
    """
    Like :attr:`RobotDemonstration.plan_adaptations`, but without the grasp watch: it reads
    the gap between the HSR's spring fingertips too narrow and stops grasps that hold.
    """

    layout: LayoutType = LayoutType.LAYOUT001
    """
    The RoboCasa kitchen layout.
    """

    style: StyleType = StyleType.STYLE001
    """
    The RoboCasa kitchen style.
    """

    seed: int = 0
    """
    The seed RoboCasa samples the task's objects and their places with.
    """

    floor_standing_height_factor: float = HSRRoboCasaRobot.floor_standing_height_factor
    """
    What the heights of every fixture standing on the floor are multiplied by, counters
    included, to fit the kitchen to the HSR. Fixtures hanging on a wall keep their height.
    """

    base_clearance: float = 0.05
    """
    How far, in metres, the HSR's base stays from the front of :attr:`faced_fixture`.
    """

    friction_cone: mujoco.mjtCone = mujoco.mjtCone.mjCONE_ELLIPTIC
    """
    The friction cone the contacts use: the elliptic cone is the exact one, where the
    default pyramid only approximates it and lets a held object creep between the
    fingers.
    """

    impedance_ratio: float = 10.0
    """
    How much harder sliding is than pressing in: MuJoCo's own guidance for grasping with
    an elliptic cone.
    """

    no_slip_iterations: int = 10
    """
    Passes spent removing the slip soft contacts leave, so a held object stays where the
    fingers hold it.
    """

    simulation_view: SimulationView | None = None
    """
    The view the running simulation is rendered into, or ``None`` to render none.
    """

    task: RoboCasaTask = field(init=False)
    """
    The task as RoboCasa composed it, loaded by :meth:`build_scene`.
    """

    environment: Any = field(init=False)
    """
    The RoboCasa environment :attr:`task` was composed in, kept so that RoboCasa can
    judge the task's outcome.
    """

    run_recorder: RoboCasaRunRecorder | None = field(init=False, default=None)
    """
    The record of the steps of the last run, if one started.
    """

    @classproperty
    def task_name(cls) -> str:
        """
        The name of the RoboCasa task, which the subclass carries.
        """
        return cls.__name__

    @classproperty
    def catalogue_robot(cls) -> type[RoboCasaRobot]:
        """
        The robot of the task catalogue that performs the task, whose status
        the task's runs update.
        """
        return HSRRoboCasaRobot

    # %% the kitchen and the HSR in it

    def build_scene(self) -> World:
        """
        The kitchen RoboCasa composes for the task, with the task's objects: RoboCasa's
        own world, so that the objects' free joints stay at the top level of the scene,
        where MuJoCo needs them.
        """
        loader = RoboCasaDatasetLoader()
        self.environment = loader.build_task_environment(
            task_name=self.task_name,
            layout_id=self.layout,
            style_id=self.style,
            seed=self.seed,
            fixture_updates=self.fixture_updates,
        )
        self.task = loader.load_task_from_environment(environment=self.environment)
        return self.task.world

    @property
    def fixture_updates(self) -> dict[str, dict[str, Any]]:
        """
        The changes to :attr:`layout`'s fixtures that apply
        :attr:`floor_standing_height_factor`, in RoboCasa's format.
        """
        return RoboCasaLayout.from_layout_type(
            layout=self.layout
        ).fixture_updates_for_counter_height(counter_height=self.counter_height)

    @property
    def counter_height(self) -> float:
        """
        How high the kitchen's lowest counters stand, in metres, once
        :attr:`floor_standing_height_factor` lowered them.
        """
        return (
            RoboCasaLayout.from_layout_type(layout=self.layout).counter_height
            * self.floor_standing_height_factor
        )

    def scene_specification(self) -> WorldSpecification:
        """
        Not read: :meth:`build_scene` takes RoboCasa's world as the scene.
        """
        return WorldSpecification()

    def robot_specification(self) -> RobotSpecification:
        return RobotSpecification(semantic_annotation_type=self.used_robot)

    def is_scene_populated(self, *, world: World) -> bool:
        return all(
            world.is_kinematic_structure_entity_in_world_by_name(name=body.name)
            for body in self.task.manipulated_objects
        )

    def build_simulated_world(self) -> World:
        """
        As :meth:`RobotDemonstration.build_simulated_world`, with the HSR at its
        :meth:`starting_pose` and its arm parked.
        """
        world = super().build_simulated_world()
        robot = self.robot_in(world=world)
        starting_pose = self.starting_pose(world=world)
        robot.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=starting_pose.position.x,
                y=starting_pose.position.y,
                yaw=starting_pose.yaw,
                reference_frame=world.root,
            )
        )
        for arm in robot.all_arms:
            arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
                world=world
            )
        return world

    def starting_pose(self, *, world: World) -> Pose2Dimensional:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: Where the HSR starts: :meth:`standing_pose_facing` where RoboCasa
            starts its own robot.
        """
        start = self.task.robot_base_pose.to_np()
        return self.standing_pose_facing(
            point=Point3Dimensional(
                x=start[0, 3], y=start[1, 3], z=start[2, 3], reference_frame=world.root
            ),
            world=world,
        )

    def build_context_extensions(self, *, world: World) -> list[ContextExtension]:
        return [RobotAccess(robot=self.robot_in(world=world))]

    def build_simulation(self, *, world: World) -> MujocoSim:
        """
        As :meth:`RobotDemonstration.build_simulation`, its steps recorded into
        :attr:`run_recorder` and rendered into :attr:`simulation_view` if there is one.
        """
        robot = self.robot_in(world=world)
        [arm] = robot.all_arms
        self.run_recorder = RoboCasaRunRecorder(
            reading=RoboCasaStepReading(environment=self.environment, world=world),
            hand=arm.end_effector.tool_frame,
            base=robot.root,
            hand_contacts=HandContacts(
                hand_bodies=frozenset(
                    body.name.name
                    for body in world.get_kinematic_structure_entities_of_branch(
                        root=arm.end_effector.root
                    )
                )
            ),
        )
        observers: list[SimulationStepObserver] = [self.run_recorder]
        if self.simulation_view is not None:
            observers.append(
                RobotFollowingVideo(view=self.simulation_view, followed_body=robot.root)
            )
        return ObservedMujocoSim(
            observers=observers,
            fixture_mechanisms=self.fixture_mechanisms_in(world=world),
            world=world,
            headless=self.headless,
            cone=self.friction_cone,
            impratio=self.impedance_ratio,
            noslip_iterations=self.no_slip_iterations,
        )

    def fixture_mechanisms_in(self, *, world: World) -> list[FixtureMechanism]:
        """
        :param world: The world holding the kitchen.
        :return: The mechanisms of the kitchen's fixtures that move on their own in
            RoboCasa, one for each such fixture.
        """
        return [
            ElectricKettleLidRelease.from_kettle(kettle=fixture, world=world)
            for fixture in self.environment.fixtures.values()
            if isinstance(fixture, ElectricKettle)
        ]

    # %% the outcome

    def is_successful(self, *, world: World) -> bool:
        """
        :param world: The world the task was performed in, in its final state.
        :return: Whether RoboCasa counts the task as done once it went through the
            recorded steps of the run, if any, and then the state of ``world``, taking
            the HSR's hand and base for its own robot's.
        """
        robot = self.robot_in(world=world)
        [arm] = robot.all_arms
        hand = arm.end_effector.tool_frame
        recorded = [] if self.run_recorder is None else self.run_recorder.steps
        final = RoboCasaStepReading(
            environment=self.environment, world=world
        ).read_step(hand=hand, base=robot.root)
        return RoboCasaSuccessCondition(environment=self.environment).is_met_after(
            steps=[*recorded, final]
        )

    # %% where the HSR stands

    def robot_in(self, *, world: World) -> HSRB:
        """
        :return: The HSR of ``world``.
        """
        [robot] = world.get_semantic_annotations_by_type(
            semantic_annotation_type=self.used_robot
        )
        return robot

    @property
    def heading(self) -> float:
        """
        The direction the HSR faces its fixture in, as a yaw in the kitchen's frame:
        the one RoboCasa faces its own robot in.
        """
        start = self.task.robot_base_pose.to_np()
        return float(np.arctan2(start[1, 0], start[0, 0]))

    @property
    def faced_fixture(self) -> Body:
        """
        The fixture the HSR stands in front of while it works: the counter the task
        refers to.
        """
        return self.task.referenced_fixtures[FixtureReference.COUNTER]

    def counter_under(self, *, fixture: Any) -> Body:
        """
        :param fixture: A RoboCasa fixture standing on a counter.
        :return: The counter RoboCasa puts ``fixture`` on.
        """
        counter = self.environment.get_fixture(FixtureType.COUNTER, ref=fixture)
        return self.task.world.get_body_by_name(name=counter.root_body)

    @property
    def moved_object(self) -> Body:
        """
        The object the task moves.
        """
        return self.task_object(role=TaskObject.OBJECT)

    def task_object(self, *, role: TaskObject) -> Body:
        """
        :return: The root body of the object RoboCasa added for ``role``.
        """
        [body] = [
            body for body in self.task.manipulated_objects if body.name.name == role
        ]
        return body

    @property
    def facing(self) -> np.ndarray:
        """
        The unit vector along :attr:`heading`, in the kitchen's floor plane.
        """
        return np.array([np.cos(self.heading), np.sin(self.heading)])

    @property
    def leftwards(self) -> np.ndarray:
        """
        The unit vector to the left of :attr:`facing`, in the kitchen's floor plane.
        """
        return np.array([-self.facing[1], self.facing[0]])

    def extent_along_heading(self, *, body: Body, world: World) -> ExtentAlongDirection:
        """
        :param body: A body of the kitchen or of the HSR.
        :param world: The world holding ``body``.
        :return: How far the bounding box of ``body``'s collision reaches along
            :attr:`facing`.
        """
        return self.extent_along(direction=self.facing, body=body, world=world)

    def extent_along(
        self, *, direction: np.ndarray, body: Body, world: World
    ) -> ExtentAlongDirection:
        """
        :param direction: A unit vector in the kitchen's floor plane.
        :param body: A body of the kitchen or of the HSR.
        :param world: The world holding ``body``.
        :return: How far the bounding box of ``body``'s collision reaches along
            ``direction``.
        """
        box = body.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        distances = [
            float(np.dot([x, y], direction))
            for x in (box.min_x, box.max_x)
            for y in (box.min_y, box.max_y)
        ]
        return ExtentAlongDirection(nearest=min(distances), farthest=max(distances))

    def standing_distance(self, *, world: World) -> float:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: How far along :attr:`facing` the HSR's root stands when its base is
            :attr:`base_clearance` before the front of :attr:`faced_fixture`.
        """
        robot = self.robot_in(world=world)
        base_box = robot.mobile_base.root.collision.bounding_box_collection_in_frame(
            reference_frame=robot.root
        ).bounding_box()
        fixture_front = self.extent_along_heading(
            body=self.faced_fixture, world=world
        ).nearest
        return fixture_front - base_box.max_x - self.base_clearance

    def standing_pose_facing(
        self, *, point: Point3Dimensional, world: World
    ) -> Pose2Dimensional:
        """
        :param point: What the HSR's hand is to reach, in the kitchen's frame.
        :param world: The world holding the HSR and the kitchen.
        :return: Where the HSR stands to reach ``point``: facing along :attr:`heading`,
            its base :attr:`base_clearance` before the front of :attr:`faced_fixture`, and
            its arm, not its base, in line with ``point``.
        """
        robot = self.robot_in(world=world)
        facing = self.facing
        arm_root = world.get_connection_by_name(name=HSRBJoint.ARM_FLEX).child
        arm_offset = float(
            world.compute_forward_kinematics(root=robot.root, tip=arm_root).to_np()[
                1, 3
            ]
        )
        target = np.array([float(point.x), float(point.y)])
        distance_ahead = float(np.dot(target, facing)) - self.standing_distance(
            world=world
        )
        x, y = target - distance_ahead * facing - arm_offset * self.leftwards
        return Pose2Dimensional.from_xy_yaw(
            x=x, y=y, yaw=self.heading, reference_frame=world.root
        )

    def standing_pose_clear_of_furniture(
        self, *, pose: Pose2Dimensional, world: World
    ) -> Pose2Dimensional:
        """
        :param pose: Where the HSR would stand.
        :param world: The world holding the HSR and the kitchen.
        :return: ``pose``, moved back from where it faces until the HSR's round base is
            at least :attr:`base_clearance` away from everything ahead of it.
        """
        robot = self.robot_in(world=world)
        base_radius = float(
            robot.mobile_base.root.collision.bounding_box_collection_in_frame(
                reference_frame=robot.root
            )
            .bounding_box()
            .max_x
        )
        kept_free = base_radius + self.base_clearance
        position = np.array([float(pose.x), float(pose.y)])
        yaw = float(pose.yaw)
        facing = np.array([np.cos(yaw), np.sin(yaw)])
        leftwards = np.array([-facing[1], facing[0]])
        ahead = float(position @ facing)
        sideways = float(position @ leftwards)
        distances = [ahead]
        for body in self.furniture_beside_base(world=world):
            depth = self.extent_along(direction=facing, body=body, world=world)
            gap = self.extent_along(
                direction=leftwards, body=body, world=world
            ).distance_to(coordinate=sideways)
            if gap < kept_free and depth.farthest > ahead:
                distances.append(depth.nearest - np.sqrt(kept_free**2 - gap**2))
        x, y = position + (min(distances) - ahead) * facing
        return Pose2Dimensional.from_xy_yaw(
            x=x, y=y, yaw=yaw, reference_frame=world.root
        )

    def furniture_beside_base(self, *, world: World) -> list[Body]:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: The bodies of the kitchen the HSR's base could drive into: those that
            reach into the heights between the bottom and the top of the base.
        """
        robot = self.robot_in(world=world)
        base = robot.mobile_base.root.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        robot_bodies = set(
            world.get_kinematic_structure_entities_of_branch(root=robot.root)
        )
        furniture = []
        for body in world.bodies_with_collision:
            box = body.collision.bounding_box_collection_in_frame(
                reference_frame=world.root
            ).bounding_box()
            reaches_beside_base = box.min_z < base.max_z and box.max_z > base.min_z
            if body not in robot_bodies and reaches_beside_base:
                furniture.append(body)
        return furniture
