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

import numpy as np
from typing_extensions import Any

from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

from experiments.hsr_robocasa.pressing import HandPlacement, HSRPressingTask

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
class TurnOnBlender(HSRPressingTask):
    """
    Press the power button of the blender RoboCasa picks with the front of the closed
    fingers and draw them back, which releases the button and turns the blender on.
    """

    approach_distance: float = 0.03
    """
    How far, in metres, before the button's face the fingers stop before they press,
    and draw back to after.
    """

    finger_overhang: float = 0.005
    """
    How far, in metres, the fingers' lower edge reaches below the button's, so that the
    front of the fingers covers the button while staying above what lies below it.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.blender

    def button_in(self, *, world: World) -> VolumetricBoundingBox:
        """
        :return: The box around the blender's power button, in the kitchen's frame.
        """
        return (
            world.get_body_by_name(
                name=f"{self.appliance.naming_prefix}{BlenderPart.POWER_BUTTON}"
            )
            .collision.bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
        )

    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: The middle of the button.
        """
        button = self.button_in(world=world)
        return Point3Dimensional(
            x=(button.min_x + button.max_x) / 2,
            y=(button.min_y + button.max_y) / 2,
            z=(button.min_z + button.max_z) / 2,
            reference_frame=world.root,
        )

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        Before the button, the gap between the fingers in line with its middle, then
        pressed into it, then drawn back.
        """
        button = self.button_in(world=world)
        across = self.across(
            point=np.array(
                [(button.min_x + button.max_x) / 2, (button.min_y + button.max_y) / 2]
            )
        )
        height = button.min_z - self.finger_overhang + fingers.max_x
        face = self.nearest_along_heading(box=button)
        before = np.array(
            [
                *(
                    across
                    + (face - self.approach_distance - fingers.max_z) * self.facing
                ),
                height,
            ]
        )
        pressed = np.array(
            [
                *(across + (face + self.press_depth - fingers.max_z) * self.facing),
                height,
            ]
        )
        return [
            HandPlacement(position=before, touches_the_appliance=False),
            HandPlacement(position=pressed, touches_the_appliance=True),
            HandPlacement(position=before, touches_the_appliance=True),
        ]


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
