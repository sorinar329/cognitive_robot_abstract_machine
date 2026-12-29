"""
What RoboCasa's pick-and-place tasks at the blender share when the HSR performs them:

where the blender stands and how much room the open hand needs beside it.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

import numpy as np

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceTask

# %% the task


@dataclass(kw_only=True)
class HSRBlenderPickPlaceTask(HSRPickPlaceTask, ABC):
    """
    A pick-and-place task whose object lies beside or on the blender, or ends there.
    """

    open_hand_reach: float = 0.1
    """
    How far the HSR's open hand reaches to either side of its middle, in metres.
    """

    def blender_in(self, *, world: World) -> Body:
        """
        :return: The root body of the blender.
        """
        return world.get_body_by_name(name=self.environment.blender.root_body)

    def jug_in(self, *, world: World) -> Body:
        """
        :return: The wall of the blender's jug, open at its top.
        """
        return world.get_body_by_name(
            name=f"{self.environment.blender.naming_prefix}pitcher"
        )

    @property
    def leftwards(self) -> np.ndarray:
        """
        The unit vector to the left of :attr:`facing`, in the kitchen's floor plane.
        """
        return np.array([-self.facing[1], self.facing[0]])

    def hand_distance_beside_blender(self, *, world: World) -> float:
        """
        :param world: The world holding the blender.
        :return: How far to the side of the blender's middle the middle of the open hand
            has to be at least to pass beside the blender, in metres.
        """
        blender = self.extent(body=self.blender_in(world=world))
        half_width = float(
            np.abs(self.leftwards) @ [float(blender.depth), float(blender.width)] / 2
        )
        return half_width + self.open_hand_reach
