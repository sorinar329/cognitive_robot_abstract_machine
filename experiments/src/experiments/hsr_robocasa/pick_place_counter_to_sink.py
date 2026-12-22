"""
RoboCasa's PickPlaceCounterToSink, performed by the HSR in MuJoCo: pick the object from
the counter and place it in the sink.

Run it with::

    python -m experiments.hsr_robocasa.pick_place_counter_to_sink [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactStiffness
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceTask
from experiments.hsr_robocasa.robocasa_task import FixtureReference

# %% the task


@dataclass(kw_only=True)
class PickPlaceCounterToSink(HSRPickPlaceTask):
    """
    Pick the object from the counter and place it in the sink: the HSR sets the object
    down on the near half of the sink's widest basin.
    """

    grasp_pitch: float = np.pi / 3
    """
    As :attr:`HSRPickPlaceTask.grasp_pitch`, steep enough that the fingers keep hold of
    small objects, such as a salt shaker, as they lift them.
    """

    release_clearance: float = 0.1
    """
    As :attr:`HSRPickPlaceTask.release_clearance`, above the basin's floor: high enough
    that the hand, pitched by :attr:`grasp_pitch`, stays above the basin's front wall.
    """

    fingertip_stiffness: ContactStiffness = field(
        default_factory=lambda: ContactStiffness(
            time_constant=timedelta(milliseconds=2)
        )
    )
    """
    As :attr:`HSRPickPlaceTask.fingertip_stiffness`, stiff enough that the fingertips do
    not sink into an object of a few grams, which would stay wedged onto one of them.
    """

    @property
    def sink(self) -> Body:
        """
        The sink the object is set down in.
        """
        return self.task.referenced_fixtures[FixtureReference.SINK]

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Over the middle of the near half of the sink's widest basin.
        """
        floor = self.basin_floor()
        depth = abs(float(np.dot([floor.depth, floor.width], np.abs(self.facing))))
        x, y = (
            np.array([float(floor.center.x), float(floor.center.y)])
            - (depth / 4) * self.facing
        )
        return self.release_pose(x=x, y=y, support_height=floor.max_z, world=world)

    def basin_floor(self) -> VolumetricBoundingBox:
        """
        :return: The floor of the sink's widest basin, in the kitchen's frame: the
            widest of the sink's collision boxes that lies flat.
        """
        world = self.sink._world
        boxes = self.sink.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_boxes
        return max(
            (box for box in boxes if box.height < min(box.width, box.depth)),
            key=lambda box: box.width * box.depth,
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = PickPlaceCounterToSink(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"PickPlaceCounterToSink, seed {seed}: {'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
