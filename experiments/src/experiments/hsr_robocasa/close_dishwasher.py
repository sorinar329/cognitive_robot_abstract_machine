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

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.shape_collection import ShapeCollection

from experiments.hsr_robocasa.hinged_part_closing import HSRHingedPartClosingTask

# %% the task


@dataclass(kw_only=True)
class CloseDishwasher(HSRHingedPartClosingTask):
    """
    Push the dishwasher's door, which hangs open towards the HSR from its lower edge,
    shut along its arc: the closed fingers press its front just below its upper edge.
    """

    push_below_the_top: float = 0.08
    """
    How far, in metres, below the door's upper edge the fingers press its front.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.fxtr

    def hinge_in(self, *, world: World) -> ActiveConnection1DOF:
        [name] = self.appliance.door_joint_names
        return world.get_connection_by_name(name=name)

    def pushed_point_when_closed(self, *, world: World) -> np.ndarray:
        """
        In the middle across the door, :attr:`push_below_the_top` below its upper edge,
        on the part of its front standing out furthest at that height.
        """
        hinge = self.hinge_in(world=world)
        door = hinge.child
        with world.reset_state_context():
            hinge.position = hinge.dof.limits.lower.position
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
            return np.array(
                [*(self.across(point=middle) + front * self.facing), height]
            )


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
