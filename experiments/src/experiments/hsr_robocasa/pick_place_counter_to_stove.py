"""
RoboCasa's PickPlaceCounterToStove, performed by the HSR in MuJoCo: pick the food from
the plate on the counter and place it in the pan on the stove.

Run it with::

    python -m experiments.hsr_robocasa.pick_place_counter_to_stove [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceIntoContainerTask
from experiments.hsr_robocasa.robocasa_task import FixtureReference

# %% the task


@dataclass(kw_only=True)
class PickPlaceCounterToStove(HSRPickPlaceIntoContainerTask):
    """
    Pick the food from the plate RoboCasa puts on the counter beside the stove and place
    it in the pan on the stove.
    """

    @property
    def faced_fixture(self) -> Body:
        """
        The part of the stove that stands out furthest towards the HSR: the oven door,
        which stands out beyond the counters beside the stove.
        """
        stove = self.task.referenced_fixtures[FixtureReference.STOVE]
        world = stove._world
        return min(
            (
                body
                for body in world.get_kinematic_structure_entities_of_branch(root=stove)
                if isinstance(body, Body) and body.has_collision()
            ),
            key=lambda body: self.extent_along_heading(body=body, world=world).nearest,
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = PickPlaceCounterToStove(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"PickPlaceCounterToStove, seed {seed}: "
        f"{'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
