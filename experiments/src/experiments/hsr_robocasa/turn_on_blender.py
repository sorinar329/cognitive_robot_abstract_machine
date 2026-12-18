"""
RoboCasa's TurnOnBlender, performed by the HSR in MuJoCo: press and release the power
button of the blender RoboCasa puts on the counter.

Run it with::

    python -m experiments.hsr_robocasa.turn_on_blender [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Any

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

from experiments.hsr_robocasa.pressing import HSRButtonPressingTask

# %% the blender's parts


class BlenderPart(StrEnum):
    """
    The parts of a blender, by the ends of the names RoboCasa gives their bodies.
    """

    POWER_BUTTON = "power_button"
    """
    The button that turns the blender on once it is pressed and released.
    """


# %% the task


@dataclass(kw_only=True)
class TurnOnBlender(HSRButtonPressingTask):
    """
    Press the power button of the blender RoboCasa picks and release it, which turns
    the blender on.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.blender

    def button_in(self, *, world: World) -> VolumetricBoundingBox:
        return self.body_box_in(world=world, body_name=BlenderPart.POWER_BUTTON)


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the blender's place and its own robot's with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = TurnOnBlender(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"TurnOnBlender, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
