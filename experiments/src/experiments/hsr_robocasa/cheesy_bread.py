"""
RoboCasa's CheesyBread, performed by the HSR in MuJoCo: pick the wedge of cheese from
the counter and place it on the slice of bread on the cutting board.

Run it with::

    python -m experiments.hsr_robocasa.cheesy_bread [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import timedelta

from semantic_digital_twin.world_description.contact import ContactStiffness
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceIntoContainerTask
from experiments.hsr_robocasa.robocasa_task import TaskObject

# %% the task


@dataclass(kw_only=True)
class CheesyBread(HSRPickPlaceIntoContainerTask):
    """
    Pick the wedge of cheese from the counter and place it on the slice of bread, which
    stays on its cutting board.
    """

    fingertip_stiffness: ContactStiffness = field(
        default_factory=lambda: ContactStiffness(
            time_constant=timedelta(milliseconds=2)
        )
    )
    """
    As :attr:`HSRPickPlaceTask.fingertip_stiffness`, stiff enough that the fingertips do
    not sink into the cheese, which would stay stuck to one of them.
    """

    @property
    def moved_object(self) -> Body:
        """
        The wedge of cheese.
        """
        return self.task_object(role=TaskObject.CHEESE)

    @property
    def container(self) -> Body:
        """
        The slice of bread the cheese is set down on.
        """
        return self.task_object(role=TaskObject.BREAD)


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = CheesyBread(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"CheesyBread, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
