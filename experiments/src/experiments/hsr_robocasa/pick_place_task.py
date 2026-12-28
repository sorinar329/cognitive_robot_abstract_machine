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

    def grasp(self, *, graspable: IsGraspable) -> GraspCandidate:
        """
        :return: The grasp that takes the object at its middle, the hand coming in along
            :attr:`heading` and pitched :attr:`grasp_pitch` down, the fingers closing
            across the heading.
        """
        world = graspable.root._world
        middle = self.extent(body=graspable.root).center
        world_T_grasp = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=middle.x,
            y=middle.y,
            z=middle.z,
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
