"""
RoboCasa's OpenDrawer, performed by the HSR in MuJoCo: pull the drawer RoboCasa picks
open by its handle.

Run it with::

    python -m experiments.hsr_robocasa.open_drawer [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.container import OpenAction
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
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.robocasa_task import FixtureReference, HSRRoboCasaTask

# %% the task


@dataclass(kw_only=True)
class OpenDrawer(HSRRoboCasaTask):
    """
    Open the drawer RoboCasa picks: the HSR stands in front of it, takes its handle from
    the front with the fingers closing from above and below, and pulls the drawer out as
    far as it slides.
    """

    base_clearance: float = 0.4
    """
    As :attr:`HSRRoboCasaTask.base_clearance`: far enough back for the arm to reach the
    handle with the hand level, so the base need not back up along the fixtures beside
    the drawer, which may stand out further.
    """

    @property
    def faced_fixture(self) -> Body:
        """
        The drawer's fixture: the case the drawer slides out of.
        """
        return self.task.referenced_fixtures[FixtureReference.DRAWER]

    def starting_pose(self, *, world: World) -> Pose2Dimensional:
        """
        :return: Where RoboCasa starts its own robot: beside the drawer, clear of the
            fixtures next to it, which may stand out further than the drawer.
        """
        start = self.task.robot_base_pose.to_np()
        return Pose2Dimensional.from_xy_yaw(
            x=start[0, 3], y=start[1, 3], yaw=self.heading, reference_frame=world.root
        )

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Park the arm, stand in front of the drawer's handle and pull the drawer open.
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
                    OpenAction(grasp_candidate=self.grasp(handle=handle), arm=arm),
                ]
            )
        )
        return statechart

    def drawer_in(self, *, world: World) -> Drawer:
        """
        :return: The annotation of the drawer that slides out of :attr:`faced_fixture`.
        """
        [drawer] = [
            drawer
            for drawer in world.get_semantic_annotations_by_type(
                semantic_annotation_type=Drawer
            )
            if drawer.root.parent_kinematic_structure_entity is self.faced_fixture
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


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's drawer and its own robot's place
        with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = OpenDrawer(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"OpenDrawer, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
