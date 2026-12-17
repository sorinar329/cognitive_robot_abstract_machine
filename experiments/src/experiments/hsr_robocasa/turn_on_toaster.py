"""
RoboCasa's TurnOnToaster, performed by the HSR in MuJoCo: push down the lever of the
toaster RoboCasa puts a slice of bread in.

Run it with::

    python -m experiments.hsr_robocasa.turn_on_toaster [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from typing_extensions import Any

from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.shape_collection import ShapeCollection

from experiments.hsr_robocasa.pressing import HandPlacement, HSRPressingTask

# %% the toaster's controls


class ToasterControl(StrEnum):
    """
    The words RoboCasa finds a toaster's controls by in the names of their joints.
    """

    LEVER = "lever"
    """
    The lever that lowers the bread and turns the toaster on.
    """


# %% the task


@dataclass(kw_only=True)
class TurnOnToaster(HSRPressingTask):
    """
    Push the lever of the toaster RoboCasa picks down to the end of its slide, the
    closed fingers resting on the lever's tab from above.
    """

    finger_clearance: float = 0.005
    """
    How far, in metres, the fingertips stay before the toaster's front while they press.
    """

    approach_height: float = 0.03
    """
    How far, in metres, above the lever's tab the fingers come in before they press.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.toaster

    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: The middle of the top of the lever's tab.
        """
        tab = self.tab_in(lever=self.lever_in(world=world), world=world)
        return Point3Dimensional(
            x=(tab.min_x + tab.max_x) / 2,
            y=(tab.min_y + tab.max_y) / 2,
            z=tab.max_z,
            reference_frame=world.root,
        )

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        Above the lever's tab, then pressed down to where the tab ends its slide.
        """
        lever = self.lever_in(world=world)
        tab = self.tab_in(lever=lever, world=world)
        with world.reset_state_context():
            lever.position = lever.dof.limits.upper.position
            pressed_tab = self.tab_in(lever=lever, world=world)
        toaster_front = self.extent_along_heading(
            body=self.appliance_in(world=world), world=world
        ).nearest
        hand_xy = (
            self.across(
                point=np.array(
                    [(tab.min_x + tab.max_x) / 2, (tab.min_y + tab.max_y) / 2]
                )
            )
            + (toaster_front - self.finger_clearance - fingers.max_z) * self.facing
        )
        return [
            HandPlacement(
                position=np.array(
                    [*hand_xy, tab.max_z + fingers.max_x + self.approach_height]
                ),
                touches_the_appliance=False,
            ),
            HandPlacement(
                position=np.array(
                    [*hand_xy, pressed_tab.max_z + fingers.max_x - self.press_depth]
                ),
                touches_the_appliance=True,
            ),
        ]

    def lever_in(self, *, world: World) -> ActiveConnection1DOF:
        """
        :return: The slide of the toaster's lever, pushed down towards its upper limit.
        """
        prefix = self.appliance.naming_prefix
        [lever] = [
            connection
            for connection in world.connections
            if connection.name.name.startswith(prefix)
            and ToasterControl.LEVER in connection.name.name
        ]
        return lever

    def tab_in(
        self, *, lever: ActiveConnection1DOF, world: World
    ) -> VolumetricBoundingBox:
        """
        :return: The box, in the kitchen's frame, around the part of ``lever`` standing
            out furthest towards the HSR: the tab a finger pushes down.
        """
        boxes = [
            ShapeCollection(shapes=[shape], reference_frame=lever.child)
            .bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
            for shape in lever.child.collision.shapes
        ]
        return min(boxes, key=lambda box: self.nearest_along_heading(box=box))


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the bread and its own robot's place with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = TurnOnToaster(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"TurnOnToaster, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
