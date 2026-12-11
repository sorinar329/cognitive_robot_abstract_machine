"""
RoboCasa's CloseDrawer, performed by the HSR in MuJoCo: push the drawer RoboCasa picks,
open at the start, shut by its handle.

Run it with::

    python -m experiments.hsr_robocasa.close_drawer [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from coraplex.robot_plans.actions.core.container import CloseAction
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm

from experiments.hsr_robocasa.drawer_task import HSRDrawerTask

# %% the task


@dataclass(kw_only=True)
class CloseDrawer(HSRDrawerTask):
    """
    Close the drawer RoboCasa picks, open at the start, by pushing it in by its handle
    as far as it slides.
    """

    def drawer_action(
        self, *, grasp_candidate: GraspCandidate, arm: Arm
    ) -> CloseAction:
        return CloseAction(grasp_candidate=grasp_candidate, arm=arm)


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's drawer and its own robot's place
        with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = CloseDrawer(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"CloseDrawer, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
