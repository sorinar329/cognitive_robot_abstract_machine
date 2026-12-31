"""
RoboCasa's OpenBlenderLid, performed by the HSR in MuJoCo: take the lid off the blender
by its knob and set it down on the counter beside the blender.

Run it with::

    python -m experiments.hsr_robocasa.open_blender_lid [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from krrood_spatial_math.spatial_types import (
    Pose3Dimensional,
)
from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.blender_lid_task import HSRBlenderLidTask

with robocasa_version_assertions_relaxed():
    from robocasa.models.fixtures import FixtureType

# %% the task


@dataclass(kw_only=True)
class OpenBlenderLid(HSRBlenderLidTask):
    """
    Take the lid off the blender and set it down on the counter beside the blender, on
    the side away from the sink, the hand level all along.
    """

    lift_clearance: float = 0.03
    """
    How far above the blender the HSR lifts the lid, in metres: little, since the knob
    is almost as high as the HSR's level hand reaches.
    """

    counter_edge_clearance: float = 0.03
    """
    How far from the counter's front edge the lid is set down, in metres: near enough
    that the wrist of the level hand stays in front of the counter.
    """

    side_clearance: float = 0.03
    """
    How far the open hand stays from the blender when it lets the lid go, in metres.
    """

    # %% taking it

    def lift_distance(self) -> float:
        """
        :return: :attr:`lift_clearance`, since the lid lies on the blender.
        """
        return self.lift_clearance

    # %% setting it down

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Beside the blender, on the side away from the sink, near the counter's
            front edge.
        """
        blender = self.environment.blender
        blender_box = self.extent(body=self.blender_in(world=world))
        blender_middle = blender_box.center.to_np()
        sink = world.get_body_by_name(
            name=self.environment.get_fixture(FixtureType.SINK, ref=blender).root_body
        )
        from_sink = blender_middle[:2] - self.extent(body=sink).center.to_np()[:2]
        sideways = np.sign(from_sink @ self.leftwards) * (
            self.hand_distance_beside(box=blender_box) + self.side_clearance
        )
        lid = self.extent_along_heading(body=self.moved_object, world=world)
        ahead = (
            self.extent_along_heading(body=self.faced_fixture, world=world).nearest
            + self.counter_edge_clearance
            + (lid.farthest - lid.nearest) / 2
        )
        x, y = (
            ahead * self.facing
            + (float(blender_middle[:2] @ self.leftwards) + sideways) * self.leftwards
        )
        return self.release_pose(
            x=float(x), y=float(y), support_height=self.counter_height, world=world
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the blender's place and its own robot's with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = OpenBlenderLid(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"OpenBlenderLid, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
