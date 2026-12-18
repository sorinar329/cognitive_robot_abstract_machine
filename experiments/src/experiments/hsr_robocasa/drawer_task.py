"""
What RoboCasa's drawer tasks share when the HSR performs them: the drawer RoboCasa
picks, where the HSR starts and stands, and how its hand takes the drawer's handle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.container import MovesContainerByItsHandle
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Drawer,
    Handle,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.robocasa_task import FixtureReference, HSRRoboCasaTask

# %% the task


@dataclass(kw_only=True)
class HSRDrawerTask(HSRRoboCasaTask, ABC):
    """
    A task on the drawer RoboCasa picks: the HSR stands in front of the drawer, takes
    its handle from the front with the fingers closing from above and below, and moves
    the drawer by it with :meth:`drawer_action`.
    """

    base_clearance: float = 0.4
    """
    As :attr:`HSRRoboCasaTask.base_clearance`: far enough back for the arm to reach the
    handle with the hand level, so the base need not back up along the fixtures beside
    the drawer, which may stand out further.
    """

    @property
    def drawer_case(self) -> Body:
        """
        The fixture RoboCasa refers to as the drawer: the case the drawer slides out of.
        """
        return self.task.referenced_fixtures[FixtureReference.DRAWER]

    @property
    def faced_fixture(self) -> Body:
        """
        The drawer's front, wherever the drawer stands along its slide.
        """
        return self.drawer_in(world=self.task.world).root

    def starting_pose(self, *, world: World) -> Pose2Dimensional:
        """
        :return: Where RoboCasa starts its own robot, beside the drawer and clear of the
            fixtures next to it, which may stand out further than the drawer; moved back
            along :attr:`heading` as far as needed to keep the base
            :attr:`base_clearance` before the drawer's front, which an open drawer brings
            forward.
        """
        start = self.task.robot_base_pose.to_np()[:2, 3]
        overlap = float(np.dot(start, self.facing)) - self.standing_distance(
            world=world
        )
        x, y = start - max(overlap, 0.0) * self.facing
        return Pose2Dimensional.from_xy_yaw(
            x=x, y=y, yaw=self.heading, reference_frame=world.root
        )

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Park the arm, stand in front of the drawer's handle and move the drawer by it.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        handle = self.drawer_in(world=world).handle
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    NavigateAction(
                        planar_goal_pose=self.standing_pose_facing(
                            point=handle.root.global_pose.position, world=world
                        )
                    ),
                    self.drawer_action(
                        grasp_candidate=self.grasp(handle=handle), arm=arm
                    ),
                ]
            )
        )
        return statechart

    @abstractmethod
    def drawer_action(
        self, *, grasp_candidate: GraspCandidate, arm: Arm
    ) -> MovesContainerByItsHandle:
        """
        :param grasp_candidate: How the hand takes the drawer's handle.
        :param arm: The arm that takes it.
        :return: The action that moves the drawer by its handle as the task asks.
        """

    def drawer_in(self, *, world: World) -> Drawer:
        """
        :return: The annotation of the drawer that slides out of :attr:`drawer_case`.
        """
        [drawer] = [
            drawer
            for drawer in world.get_semantic_annotations_by_type(
                semantic_annotation_type=Drawer
            )
            if drawer.root.parent_kinematic_structure_entity is self.drawer_case
        ]
        return drawer

    def grasp(self, *, handle: Handle) -> GraspCandidate:
        """
        :return: The grasp that takes ``handle`` at the middle of its bar, the part
            standing out furthest from the drawer, with the hand level and coming in
            along :attr:`heading`, turned so the fingers close across the bar from above
            and below.
        """
        world = handle.root._world
        bar_middle = min(
            (
                (handle.root.global_pose.to_np() @ shape.origin.to_np())[:3, 3]
                for shape in handle.root.collision.shapes
            ),
            key=lambda middle: float(np.dot(middle[:2], self.facing)),
        )
        world_T_grasp = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=bar_middle[0],
            y=bar_middle[1],
            z=bar_middle[2],
            roll=np.pi / 2,
            yaw=self.heading,
            reference_frame=world.root,
        )
        return GraspCandidate(
            graspable=handle,
            grasp_pose=world.transform(
                spatial_object=world_T_grasp.pose, target_frame=handle.root
            ),
        )
