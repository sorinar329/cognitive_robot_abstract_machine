"""
RoboCasa's NavigateKitchen, performed by the HSR in MuJoCo: drive from one fixture of
the kitchen to another and face it.

Run it with::

    python -m experiments.hsr_robocasa.navigate_kitchen [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.navigation import PathPlanningNavigateAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask

# %% the task


@dataclass(kw_only=True)
class NavigateKitchen(HSRRoboCasaTask):
    """
    Drive around the furniture to the fixture RoboCasa names and face it, the arm
    parked.
    """

    path_clearance: float = 0.03
    """
    How far, in metres, the HSR's base stays from the furniture on its way: less than
    :attr:`base_clearance`, so that it can stand where it starts and arrives.
    """

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Park the arm and drive to :meth:`goal_standing_pose`.
        """
        robot = context.require_extension(extension_type=RobotAccess).robot
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    PathPlanningNavigateAction(
                        planar_goal_pose=self.goal_standing_pose(world=context.world),
                        obstacle_clearance=self.path_clearance,
                    ),
                ]
            )
        )
        return statechart

    def starting_pose(self, *, world: World) -> Pose2Dimensional:
        """
        :return: Where RoboCasa starts its own robot, moved back where the HSR's base is
            too wide to stand there.
        """
        start = self.task.robot_base_pose.to_np()
        return self.standing_pose_clear_of_furniture(
            pose=Pose2Dimensional.from_xy_yaw(
                x=start[0, 3],
                y=start[1, 3],
                yaw=self.heading,
                reference_frame=world.root,
            ),
            world=world,
        )

    def goal_standing_pose(self, *, world: World) -> Pose2Dimensional:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: Where RoboCasa wants the robot to stand, moved back where the HSR's base
            is too wide to stand there.
        """
        x, y, _ = self.environment.target_pos
        return self.standing_pose_clear_of_furniture(
            pose=Pose2Dimensional.from_xy_yaw(
                x=x,
                y=y,
                yaw=self.environment.target_ori[2],
                reference_frame=world.root,
            ),
            world=world,
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the two fixtures with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = NavigateKitchen(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"NavigateKitchen, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
