"""
RoboCasa's StartCoffeeMachine, performed by the HSR in MuJoCo: press and release a
start button of the coffee machine RoboCasa puts on the counter.

Run it with::

    python -m experiments.hsr_robocasa.start_coffee_machine [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from typing_extensions import Any

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

from experiments.hsr_robocasa.pressing import (
    FingerSpread,
    HandPlacement,
    HSRButtonPressingTask,
)

# %% the coffee machine's parts


class CoffeeMachinePart(StrEnum):
    """
    The parts of a coffee machine, by the ends of the names RoboCasa gives their
    bodies.
    """

    LOWER_START_BUTTON = "Button002"
    """
    The lower of the machine's two start buttons; pressing either starts it.
    """


# %% the task


@dataclass(kw_only=True)
class StartCoffeeMachine(HSRButtonPressingTask):
    """
    Press the lower start button of the coffee machine RoboCasa picks and draw the hand
    back, so that the machine pours and the hand ends away from the buttons.
    """

    finger_spread: FingerSpread = FingerSpread.ONE_ABOVE_THE_OTHER
    """
    One above the other, so the hand fits between the button and the machine's body
    standing out beside it.
    """

    retreat_distance: float = 0.15
    """
    How far, in metres, the hand draws back further once it released the button, so
    that it ends more than RoboCasa's 15 cm from the machine's start buttons.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.coffee_machine

    def button_in(self, *, world: World) -> VolumetricBoundingBox:
        return self.body_box_in(
            world=world, body_name=CoffeeMachinePart.LOWER_START_BUTTON
        )

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        :meth:`HSRButtonPressingTask.hand_placements`, then drawn back by
        :attr:`retreat_distance`.
        """
        placements = super().hand_placements(world=world, fingers=fingers)
        released = placements[-1].position
        retreated = np.array(
            [*(released[:2] - self.retreat_distance * self.facing), released[2]]
        )
        return [
            *placements,
            HandPlacement(position=retreated, touches_the_appliance=False),
        ]


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the machine's place and its own robot's with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = StartCoffeeMachine(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"StartCoffeeMachine, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
