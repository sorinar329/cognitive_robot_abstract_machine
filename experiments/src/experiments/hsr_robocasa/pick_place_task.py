"""
What RoboCasa's pick-and-place tasks share when the HSR performs them: taking the task's
object with the hand pitched down, carrying it to where the task wants it and letting it
go there.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import (
    ContactFriction,
    ContactParameters,
    ContactStiffness,
)
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask, TaskObject

# %% the task


@dataclass(kw_only=True)
class HSRPickPlaceTask(HSRRoboCasaTask, ABC):
    """
    A task that moves RoboCasa's object: the HSR stands in front of the object, takes it
    with its hand pitched down, stands in front of :meth:`goal_pose` and lets the object
    go there.
    """

    grasp_pitch: float = np.pi / 4
    """
    How steeply the hand comes down onto the object, in radians below the horizontal.
    """

    release_clearance: float = 0.02
    """
    How far above what it is set down on the HSR lets the object go, in metres.
    """

    impedance_ratio: float = 1.0
    """
    As :attr:`HSRRoboCasaTask.impedance_ratio`, at MuJoCo's own default: with sliding
    made harder, an object the fingers pressed into the hand stays stuck to them once
    they open, and leaves with the hand.
    """

    lift_clearance: float = 0.1
    """
    How far above the counters the HSR lifts the object's lowest point once it holds it,
    in metres, so the object leaves a sink or a container it is taken from.
    """

    lowest_grasp_height: float | None = None
    """
    How far above the counter the HSR takes the object at least, in metres, so that the
    fingertips of the pitched hand stay off the counter when they take a flat object, or
    ``None`` to always take the object at its middle.
    """

    open_hand_reach: float = 0.1
    """
    How far the HSR's open hand reaches to either side of its middle, in metres.
    """

    fingertip_stiffness: ContactStiffness = field(default_factory=ContactStiffness)
    """
    How stiff the contacts of the HSR's fingertips are, at MuJoCo's own default.
    """

    def build_simulated_world(self) -> World:
        """
        As :meth:`HSRRoboCasaTask.build_simulated_world`, the contacts of the HSR's
        fingertips as stiff as :attr:`fingertip_stiffness`.
        """
        world = super().build_simulated_world()
        [arm] = self.robot_in(world=world).all_arms
        ContactParameters(
            friction=ContactFriction(), stiffness=self.fingertip_stiffness
        ).apply_to(bodies=arm.end_effector.fingertips.both)
        return world

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Raise the torso, park the arm, take the object, carry it to :meth:`goal_pose`
        and let it go there.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        graspable = self.graspable_in(world=world)
        object_pose = self.moved_object.global_pose
        goal_pose = self.goal_pose(world=world)
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    ParkArmsAction(arms=robot.all_arms),
                    NavigateAction(
                        planar_goal_pose=self.standing_pose_facing(
                            point=object_pose.position, world=world
                        )
                    ),
                    PickUpAction(
                        grasp_candidate=self.grasp(graspable=graspable),
                        arm=arm,
                        retreat_distance=self.lift_distance(),
                    ),
                    *self.steps_before_carrying(arm=arm, world=world),
                    NavigateAction(
                        planar_goal_pose=self.standing_pose_facing(
                            point=goal_pose.position, world=world
                        )
                    ),
                    PlaceAction(
                        arm=arm,
                        graspable=graspable,
                        goal_pose=goal_pose,
                        retreat_distance=self.release_descent(world=world),
                    ),
                    ParkArmsAction(arms=robot.all_arms),
                ]
            )
        )
        return statechart

    def steps_before_carrying(self, *, arm: Arm, world: World) -> list[StatechartNode]:
        """
        :param arm: The arm that holds the object.
        :param world: The world holding the HSR and the kitchen.
        :return: What the HSR does with the lifted object before it drives to where it
            lets it go: nothing, unless a task has to.
        """
        return []

    @abstractmethod
    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: Where the object is let go, in the kitchen's frame.
        """

    def release_pose(
        self, *, x: float, y: float, support_height: float, world: World
    ) -> Pose3Dimensional:
        """
        :param x: Where along the kitchen's x-axis the object is let go.
        :param y: Where along the kitchen's y-axis the object is let go.
        :param support_height: The height of what the object is set down on.
        :param world: The world holding the object.
        :return: The pose that lets the object go with its lowest point
            :attr:`release_clearance` above ``support_height``, turned as it stands now.
        """
        object_box = self.moved_object.collision.bounding_box_collection_in_frame(
            reference_frame=self.moved_object
        ).bounding_box()
        return Pose3Dimensional(
            position=Point3Dimensional(
                x=x,
                y=y,
                z=support_height - object_box.min_z + self.release_clearance,
                reference_frame=world.root,
            ),
            orientation=self.moved_object.global_pose.quaternion,
            reference_frame=world.root,
        )

    def lift_distance(self) -> float:
        """
        :return: How far the HSR lifts the object once it holds it: until the object's
            lowest point is :attr:`lift_clearance` above :attr:`counter_height`.
        """
        return (
            self.counter_height
            + self.lift_clearance
            - self.extent(body=self.moved_object).min_z
        )

    def release_descent(self, *, world: World) -> float:
        """
        :param world: The world holding the object.
        :return: How far the HSR lowers the object to :meth:`goal_pose`, in metres.
        """
        return PlaceAction.retreat_distance

    def graspable_in(self, *, world: World) -> IsGraspable:
        """
        :return: The annotation of the object to move.
        """
        [graspable] = [
            annotation
            for annotation in world.get_semantic_annotations_by_type(
                semantic_annotation_type=IsGraspable
            )
            if annotation.root is self.moved_object
        ]
        return graspable

    def boxes_beside_object(self, *, world: World) -> list[VolumetricBoundingBox]:
        """
        :param world: The world holding the kitchen.
        :return: The boxes, in the kitchen's frame, of what stands so close to the object
            that the open hand has to come down beside it: none, unless a task has any.
        """
        return []

    def hand_distance_beside(self, *, box: VolumetricBoundingBox) -> float:
        """
        :param box: The box of something in the kitchen, in the kitchen's frame.
        :return: How far to the side of the middle of ``box`` the middle of the open hand
            has to be at least to pass beside it, in metres.
        """
        return self.half_extent(box=box, direction=self.leftwards) + (
            self.open_hand_reach
        )

    @staticmethod
    def half_extent(*, box: VolumetricBoundingBox, direction: np.ndarray) -> float:
        """
        :param box: A box in the kitchen's frame.
        :param direction: A unit vector in the kitchen's floor plane.
        :return: How far ``box`` reaches from its middle along ``direction``.
        """
        return float(np.abs(direction) @ [float(box.depth), float(box.width)] / 2)

    def sideways_shift_beside(
        self, *, box: VolumetricBoundingBox, grasped: VolumetricBoundingBox
    ) -> float:
        """
        :param box: The box of something in the kitchen, in the kitchen's frame.
        :param grasped: The box of the object the hand takes, in the kitchen's frame.
        :return: How far along :attr:`leftwards` the hand has to move from the middle of
            ``grasped`` to come down beside ``box``, 0 if ``box`` begins beyond
            ``grasped``, where the hand does not reach.
        """
        from_box = grasped.center.to_np()[:2] - box.center.to_np()[:2]
        gap_beyond_object = -float(from_box @ self.facing) - (
            self.half_extent(box=box, direction=self.facing)
            + self.half_extent(box=grasped, direction=self.facing)
        )
        if gap_beyond_object > 0:
            return 0.0
        sideways = float(from_box @ self.leftwards)
        missing_room = max(0.0, self.hand_distance_beside(box=box) - abs(sideways))
        return float(np.sign(sideways)) * missing_room

    def grasp(self, *, graspable: IsGraspable) -> GraspCandidate:
        """
        :return: The grasp of :meth:`centred_grasp`, moved sideways as far as the open
            hand needs to come down beside :meth:`boxes_beside_object`, but not so far
            that a fingertip comes down on the object.
        """
        world = graspable.root._world
        grasped = self.extent(body=graspable.root)
        shift = max(
            (
                self.sideways_shift_beside(box=box, grasped=grasped)
                for box in self.boxes_beside_object(world=world)
            ),
            key=abs,
            default=0.0,
        )
        [arm] = self.robot_in(world=world).all_arms
        room_between_fingertips = max(
            0.0,
            arm.end_effector.separation_when_open / 2
            - self.half_extent(box=grasped, direction=self.leftwards),
        )
        x, y = (
            np.clip(shift, -room_between_fingertips, room_between_fingertips)
            * self.leftwards
        )
        return self.moved_grasp(grasp=self.centred_grasp(graspable=graspable), x=x, y=y)

    @staticmethod
    def moved_grasp(
        *, grasp: GraspCandidate, x: float = 0.0, y: float = 0.0, z: float = 0.0
    ) -> GraspCandidate:
        """
        :param grasp: The grasp to move.
        :param x: How far it moves along the kitchen's x-axis, in metres.
        :param y: How far it moves along the kitchen's y-axis, in metres.
        :param z: How far it moves up, in metres.
        :return: ``grasp`` with the hand moved that far, turned as before.
        """
        world = grasp.graspable.root._world
        world_T_grasp = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, z=z, reference_frame=world.root
            )
            @ grasp.world_T_grasp.to_coordinate_change()
        ).pose
        return GraspCandidate(
            graspable=grasp.graspable,
            grasp_pose=world.transform(
                spatial_object=world_T_grasp, target_frame=grasp.graspable.root
            ),
        )

    def centred_grasp(self, *, graspable: IsGraspable) -> GraspCandidate:
        """
        :return: The grasp that takes the object at its middle, or above it at
            :attr:`lowest_grasp_height`, the hand coming in along :attr:`heading` and
            pitched :attr:`grasp_pitch` down, the fingers closing across the heading.
        """
        world = graspable.root._world
        middle = self.extent(body=graspable.root).center
        height = float(middle.z)
        if self.lowest_grasp_height is not None:
            height = max(height, self.counter_height + self.lowest_grasp_height)
        world_T_grasp = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=middle.x,
            y=middle.y,
            z=height,
            pitch=self.grasp_pitch,
            yaw=self.heading,
            reference_frame=world.root,
        )
        return GraspCandidate(
            graspable=graspable,
            grasp_pose=world.transform(
                spatial_object=world_T_grasp.pose, target_frame=graspable.root
            ),
        )

    @staticmethod
    def extent(*, body: Body) -> VolumetricBoundingBox:
        """
        :return: The axis-aligned box the collision geometry of ``body`` and of the
            bodies it carries occupies in its world's frame.
        """
        world = body._world
        return BoundingBoxCollection.merge_all(
            collections=(
                carried.collision.bounding_box_collection_in_frame(
                    reference_frame=world.root
                )
                for carried in world.get_kinematic_structure_entities_of_branch(
                    root=body
                )
                if isinstance(carried, Body) and carried.has_collision()
            ),
            reference_frame=world.root,
        ).bounding_box()


# %% setting the object down in a container


@dataclass(kw_only=True)
class HSRPickPlaceIntoContainerTask(HSRPickPlaceTask, ABC):
    """
    A pick-and-place task that ends with the object in or on the container RoboCasa
    adds, which RoboCasa counts while the object touches the container near the
    container's origin.
    """

    @property
    def container(self) -> Body:
        """
        The container the object is set down in or on.
        """
        return self.task_object(role=TaskObject.CONTAINER)

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Over the container's origin, above the container's top.
        """
        origin = self.container.global_pose.position
        return self.release_pose(
            x=float(origin.x),
            y=float(origin.y),
            support_height=self.extent(body=self.container).max_z,
            world=world,
        )
