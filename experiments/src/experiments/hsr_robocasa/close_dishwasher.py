"""
RoboCasa's CloseDishwasher, performed by the HSR in MuJoCo: push the tilted-open door of
the dishwasher under the counter shut with the front of the closed fingers.

Run it with::

    python -m experiments.hsr_robocasa.close_dishwasher [SEED]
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
from semantic_digital_twin.world_description.shape_collection import ShapeCollection

from experiments.hsr_robocasa.pressing import HandPlacement, HSRPressingTask

# %% the task


@dataclass(kw_only=True)
class CloseDishwasher(HSRPressingTask):
    """
    Push the dishwasher's door, which hangs open towards the HSR from its lower edge,
    shut along its arc: the closed fingers press its front just below its upper edge.
    """

    push_below_the_top: float = 0.08
    """
    How far, in metres, below the door's upper edge the fingers press its front.
    """

    approach_distance: float = 0.05
    """
    How far, in metres, before the open door's front the fingers stop before they push.
    """

    push_steps: int = 6
    """
    Into how many equal turns of the door the push along its arc is divided.
    """

    closing_depth: float = 0.005
    """
    How far, in metres, past the closed door's front the fingers push at the end, so
    that the door, not the arm's tolerance, ends the push.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.fxtr

    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: Where the fingers first press the open door's front.
        """
        hinge = self.door_hinge_in(world=world)
        x, y, z = self.pushed_point_at(hinge=hinge, opening=hinge.position, world=world)
        return Point3Dimensional(x=x, y=y, z=z, reference_frame=world.root)

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        Before the open door's front, then pressing its front at the openings the door
        passes through as it shuts, ending past the closed door's front.
        """
        hinge = self.door_hinge_in(world=world)
        opening = hinge.position
        facing = np.array([*self.facing, 0.0])
        first = self.pushed_point_at(hinge=hinge, opening=opening, world=world)
        placements = [
            HandPlacement(
                position=first - (self.approach_distance + fingers.max_z) * facing,
                touches_the_appliance=False,
            )
        ]
        for step in range(1, self.push_steps + 1):
            pushed = self.pushed_point_at(
                hinge=hinge,
                opening=opening * (1 - step / self.push_steps),
                world=world,
            )
            depth = self.closing_depth if step == self.push_steps else 0.0
            placements.append(
                HandPlacement(
                    position=pushed - (fingers.max_z - depth) * facing,
                    touches_the_appliance=True,
                )
            )
        return placements

    def pushed_point_at(
        self, *, hinge: ActiveConnection1DOF, opening: float, world: World
    ) -> np.ndarray:
        """
        :return: The point of the door's front the fingers press, in the kitchen's
            frame, with the door open by ``opening``: in the middle across the door,
            :attr:`push_below_the_top` below its upper edge once it is shut, on the
            part of its front standing out furthest at that height.
        """
        door = hinge.child
        with world.reset_state_context():
            hinge.position = 0.0
            closed = door.collision.bounding_box_collection_in_frame(
                reference_frame=world.root
            ).bounding_box()
            middle = np.array(
                [(closed.min_x + closed.max_x) / 2, (closed.min_y + closed.max_y) / 2]
            )
            height = closed.max_z - self.push_below_the_top
            front = min(
                self.nearest_along_heading(box=box)
                for box in (
                    ShapeCollection(shapes=[shape], reference_frame=door)
                    .bounding_box_collection_in_frame(reference_frame=world.root)
                    .bounding_box()
                    for shape in door.collision.shapes
                )
                if box.min_z <= height <= box.max_z
            )
            on_the_front = np.array(
                [*(self.across(point=middle) + front * self.facing), height, 1.0]
            )
            door_T_point = np.linalg.inv(door.global_pose.to_np()) @ on_the_front
            hinge.position = opening
            return (door.global_pose.to_np() @ door_T_point)[:3]

    def door_hinge_in(self, *, world: World) -> ActiveConnection1DOF:
        """
        :return: The hinge of the dishwasher's door, which opens towards its upper limit.
        """
        [name] = self.appliance.door_joint_names
        return world.get_connection_by_name(name=name)


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples its own robot's place with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = CloseDishwasher(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"CloseDishwasher, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
