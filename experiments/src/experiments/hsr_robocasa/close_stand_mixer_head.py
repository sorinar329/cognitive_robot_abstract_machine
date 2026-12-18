"""
RoboCasa's CloseStandMixerHead, performed by the HSR in MuJoCo: push the stand mixer's
tilted-up head down shut along its arc with the closed fingers.

Run it with::

    python -m experiments.hsr_robocasa.close_stand_mixer_head [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Any

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

from experiments.hsr_robocasa.hinged_part_closing import HSRLidClosingTask

# %% the stand mixer's parts


class StandMixerPart(StrEnum):
    """
    The names RoboCasa gives the parts of a stand mixer, after the stand mixer's naming
    prefix.
    """

    HEAD_JOINT = "head_joint"
    """
    The hinge the head tilts up on, shut at its lower limit.
    """


# %% the task


@dataclass(kw_only=True)
class CloseStandMixerHead(HSRLidClosingTask):
    """
    Push the stand mixer's head, which stands tilted up above its hinge, down shut.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.stand_mixer

    def hinge_in(self, *, world: World) -> ActiveConnection1DOF:
        return world.get_connection_by_name(
            name=f"{self.appliance.naming_prefix}{StandMixerPart.HEAD_JOINT}"
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples its own robot's place with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = CloseStandMixerHead(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"CloseStandMixerHead, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
