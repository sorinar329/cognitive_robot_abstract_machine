"""
RoboCasa's TurnOnElectricKettle, performed by the HSR in MuJoCo: press down the switch
under the handle of the electric kettle RoboCasa puts on the counter.

Run it with::

    python -m experiments.hsr_robocasa.turn_on_electric_kettle [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
from typing_extensions import Any

from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.fixture_mechanisms import ElectricKettlePart
from experiments.hsr_robocasa.pressing import HandPlacement, HSRPressingTask

# %% the task


@dataclass(kw_only=True)
class TurnOnElectricKettle(HSRPressingTask):
    """
    Slide the closed fingers in under the kettle's handle, beside the kettle, press the
    switch down to the end of its slide, lift them off it and draw them back.
    """

    approach_distance: float = 0.03
    """
    How far, in metres, before the kettle the fingers stop before they slide in under
    the handle, and draw back to after.
    """

    slide_clearance: float = 0.001
    """
    How far, in metres, above the switch the hand slides in under the handle.
    """

    side_clearance: float = 0.005
    """
    How far, in metres, the hand stays beside the kettle, across the way the HSR faces.
    """

    hand_pitch: float = np.deg2rad(10)
    """
    How steeply the hand points down, in radians below the horizontal, which keeps the
    forearm above the counter's front edge however deep on the counter the kettle
    stands.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.electric_kettle

    @property
    def hand_axes(self) -> np.ndarray:
        """
        As :attr:`HSRPressingTask.hand_axes`, pitched down by :attr:`hand_pitch`.
        """
        down, sideways, forward = super().hand_axes.T
        cosine, sine = np.cos(self.hand_pitch), np.sin(self.hand_pitch)
        return np.column_stack(
            [
                cosine * down - sine * forward,
                sideways,
                cosine * forward + sine * down,
            ]
        )

    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: Where the hand presses, on the top of the switch: beside the kettle
            rather than at the switch's middle, so the arm reaches it straight.
        """
        over_xy = self.over_the_switch(world=world)
        return Point3Dimensional(
            x=float(over_xy[0]),
            y=float(over_xy[1]),
            z=self.switch_in(world=world).max_z,
            reference_frame=world.root,
        )

    def over_the_switch(self, *, world: World) -> np.ndarray:
        """
        :return: The x and y of the hand's tool frame while it presses the switch.
        """
        switch = self.switch_in(world=world)
        return self.across_beside_the_kettle(
            switch=switch, hand=self.closed_hand_in(world=world), world=world
        ) + float(
            np.dot(
                [(switch.min_x + switch.max_x) / 2, (switch.min_y + switch.max_y) / 2],
                self.facing,
            )
        ) * np.array(self.facing)

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        Before the kettle, slid in over the switch, pressed down to where the switch
        ends its slide, lifted and drawn back.
        """
        hand = self.closed_hand_in(world=world)
        switch = self.switch_in(world=world)
        slide = self.switch_slide_in(world=world)
        with world.reset_state_context():
            slide.position = slide.dof.limits.upper.position
            pressed_switch = self.switch_in(world=world)
        over_xy = self.over_the_switch(world=world)
        down = np.array([0.0, 0.0, -1.0])
        kettle_front = min(
            self.extent_along_heading(body=body, world=world).nearest
            for body in self.kettle_bodies_in(world=world)
        )
        before_xy = (
            self.across(point=over_xy)
            + (
                kettle_front
                - self.approach_distance
                - self.leading_extent(box=hand, direction=np.array([*self.facing, 0.0]))
            )
            * self.facing
        )
        slide_height = (
            switch.max_z
            + self.slide_clearance
            + self.leading_extent(box=hand, direction=down)
        )
        pressed_height = (
            pressed_switch.max_z
            + self.leading_extent(box=fingers, direction=down)
            - self.press_depth
        )
        before = np.array([*before_xy, slide_height])
        over = np.array([*over_xy, slide_height])
        return [
            HandPlacement(position=before, touches_the_appliance=False),
            HandPlacement(position=over, touches_the_appliance=True),
            HandPlacement(
                position=np.array([*over_xy, pressed_height]),
                touches_the_appliance=True,
            ),
            HandPlacement(position=over, touches_the_appliance=True),
            HandPlacement(position=before, touches_the_appliance=True),
        ]

    def across_beside_the_kettle(
        self,
        *,
        switch: VolumetricBoundingBox,
        hand: VolumetricBoundingBox,
        world: World,
    ) -> np.ndarray:
        """
        :return: The x and y across :attr:`heading` that put the closed hand
            :attr:`side_clearance` beside the switch's end at the kettle, on the
            switch's side, so that one finger covers the switch.
        """
        # the way the tool frame's y axis points with the fingers side by side
        sideways = np.array([-self.facing[1], self.facing[0]])
        switch_ends = [
            float(np.dot([x, y], sideways))
            for x in (switch.min_x, switch.max_x)
            for y in (switch.min_y, switch.max_y)
        ]
        kettle = self.appliance_in(world=world).global_pose.to_np()[:2, 3]
        if float(np.dot(kettle, sideways)) > max(switch_ends):
            hand_middle = max(switch_ends) - self.side_clearance - hand.max_y
        else:
            hand_middle = min(switch_ends) + self.side_clearance - hand.min_y
        return hand_middle * sideways

    def switch_slide_in(self, *, world: World) -> ActiveConnection1DOF:
        """
        :return: The slide of the kettle's switch, pressed down towards its upper limit.
        """
        return world.get_connection_by_name(
            name=f"{self.appliance.naming_prefix}{ElectricKettlePart.SWITCH_JOINT}"
        )

    def switch_in(self, *, world: World) -> VolumetricBoundingBox:
        """
        :return: The box around the kettle's switch, in the kitchen's frame.
        """
        return (
            world.get_body_by_name(
                name=f"{self.appliance.naming_prefix}{ElectricKettlePart.SWITCH}"
            )
            .collision.bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
        )

    def kettle_bodies_in(self, *, world: World) -> list[Body]:
        """
        :return: The bodies of the kettle that collide.
        """
        return [
            body
            for body in world.bodies
            if body.name.name.startswith(self.appliance.naming_prefix)
            and body.has_collision()
        ]


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the kettle's place and its own robot's with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = TurnOnElectricKettle(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"TurnOnElectricKettle, seed {seed}: {'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
