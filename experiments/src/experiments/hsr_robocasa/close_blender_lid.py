"""
RoboCasa's CloseBlenderLid, performed by the HSR in MuJoCo: take the blender's lid from
the counter by its knob and put it on the blender's jug.

Run it with::

    python -m experiments.hsr_robocasa.close_blender_lid [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from cramph.node import StatechartNode
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.blender_lid_task import HSRBlenderLidTask

# %% the task


@dataclass(kw_only=True)
class CloseBlenderLid(HSRBlenderLidTask):
    """
    Take the blender's lid from the counter, raise it above the jug beside the blender,
    move it over the jug and let it go there, the hand level all along.
    """

    release_clearance: float = 0.01
    """
    As :attr:`HSRPickPlaceTask.release_clearance`, small, since the knob is then almost
    as high as the HSR's level hand reaches.
    """

    carrying_clearance: float = 0.03
    """
    How far above the jug the HSR carries the lid, in metres.
    """

    # %% putting it on the jug

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Above the middle of the jug.
        """
        jug = self.extent(body=self.jug_in(world=world))
        return self.release_pose(
            x=float(jug.center.x),
            y=float(jug.center.y),
            support_height=float(jug.max_z),
            world=world,
        )

    def release_descent(self, *, world: World) -> float:
        """
        As :meth:`HSRPickPlaceTask.release_descent`: from :attr:`carrying_clearance`
        above the jug.
        """
        return self.carrying_clearance - self.release_clearance

    # %% carrying it

    def carrying_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: The lid :attr:`carrying_clearance` above the jug's height, as far along
            :attr:`heading` as the jug, beside the blender where the lid was taken.
        """
        goal = self.goal_pose(world=world)
        lid = self.moved_object.global_pose.position.to_np()[:2]
        sideways = (lid - goal.position.to_np()[:2]) @ self.leftwards
        x, y = sideways * self.leftwards
        return (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x,
                y=y,
                z=self.release_descent(world=world),
                reference_frame=world.root,
            )
            @ goal.to_coordinate_change()
        ).pose

    def steps_before_carrying(self, *, arm: Arm, world: World) -> list[StatechartNode]:
        """
        As :meth:`HSRPickPlaceTask.steps_before_carrying`: raise the lid above the jug
        the HSR drives to.
        """
        grasp = self.grasp(graspable=self.graspable_in(world=world))
        return [
            MoveManipulatorAction(
                arm=arm,
                goal_pose=arm.end_effector.tool_frame_goal_for_grasp(
                    grasp_pose=grasp.moved_to(
                        reference_T_object=self.carrying_pose(world=world)
                    )
                ),
            )
        ]


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the lid's place and its own robot's with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = CloseBlenderLid(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"CloseBlenderLid, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
