"""
What RoboCasa's pick-and-place tasks at the blender share when the HSR performs them:

where the blender and its jug stand.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceTask

# %% the task


@dataclass(kw_only=True)
class HSRBlenderPickPlaceTask(HSRPickPlaceTask, ABC):
    """
    A pick-and-place task whose object lies beside or on the blender, or ends there.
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
