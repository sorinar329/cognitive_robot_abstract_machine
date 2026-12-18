"""
RoboCasa's OpenElectricKettleLid, performed by the HSR in MuJoCo: press the button on
top of the electric kettle's handle, which releases the lid to swing open.

Run it with::

    python -m experiments.hsr_robocasa.open_electric_kettle_lid [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
from typing_extensions import Any

from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

from experiments.hsr_robocasa.fixture_mechanisms import ElectricKettlePart
from experiments.hsr_robocasa.pressing import HandPlacement, HSRPressingTask

# %% the task


@dataclass(kw_only=True)
class OpenElectricKettleLid(HSRPressingTask):
    """
    Press the lid's button down with the underside of the closed fingers, lift them off
    it and draw the hand back while the lid swings open.
    """

    approach_distance: float = 0.03
    """
    How far, in metres, above where they press the fingers stop before they press, and
    lift to after.
    """

    retreat_distance: float = 0.1
    """
    How far, in metres, the lifted hand draws back towards the HSR, away from the
    opening lid.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.electric_kettle

    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: The middle of the lid's button.
        """
        middle = self.button_middle_in(world=world)
        return Point3Dimensional(
            x=float(middle[0]),
            y=float(middle[1]),
            z=float(middle[2]),
            reference_frame=world.root,
        )

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        Above the button, pressed down to :attr:`press_depth` below its middle, lifted
        and drawn back, the fingertip nearer the kettle centred over the button.

        The button stands out of the handle around it, which stops the fingertip once it
        pressed the button.
        """
        middle = self.button_middle_in(world=world)
        fingertip = self.fingertip_nearer_the_kettle_in(world=world)
        fingertip_middle = self.hand_axes @ fingertip.center.to_np()[:3]
        pressed = np.array(
            [
                *(middle[:2] - fingertip_middle[:2]),
                middle[2] - self.press_depth + fingertip.max_x,
            ]
        )
        above = pressed + np.array([0.0, 0.0, self.approach_distance])
        drawn_back = above - self.retreat_distance * np.array([*self.facing, 0.0])
        return [
            HandPlacement(position=above, touches_the_appliance=False),
            HandPlacement(position=pressed, touches_the_appliance=True),
            HandPlacement(position=above, touches_the_appliance=True),
            HandPlacement(position=drawn_back, touches_the_appliance=True),
        ]

    def fingertip_nearer_the_kettle_in(self, *, world: World) -> VolumetricBoundingBox:
        """
        :return: The box around the closed fingertip whose middle lies nearer the
            kettle's lid, across the button, in the frame of the hand's tool.
        """
        middle = self.button_middle_in(world=world)
        lid = self.box_of_part(part=ElectricKettlePart.LID, world=world).center.to_np()[
            :3
        ]
        towards_the_kettle = np.array([*(lid[:2] - middle[:2]), 0.0])
        [arm] = self.robot_in(world=world).all_arms
        return max(
            (
                self.closed_box_in(world=world, bodies=[fingertip])
                for fingertip in arm.end_effector.fingertips.both
            ),
            key=lambda box: float(
                np.dot(self.hand_axes @ box.center.to_np()[:3], towards_the_kettle)
            ),
        )

    def button_middle_in(self, *, world: World) -> np.ndarray:
        """
        :return: The middle of the box around the lid's button, in the kitchen's frame.
        """
        return self.box_of_part(
            part=ElectricKettlePart.LID_BUTTON, world=world
        ).center.to_np()[:3]

    def box_of_part(
        self, *, part: ElectricKettlePart, world: World
    ) -> VolumetricBoundingBox:
        """
        :return: The box around the collision shapes of the kettle's ``part``, in the
            kitchen's frame.
        """
        return (
            world.get_body_by_name(name=f"{self.appliance.naming_prefix}{part}")
            .collision.bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples its own robot's place with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = OpenElectricKettleLid(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"OpenElectricKettleLid, seed {seed}: {'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
