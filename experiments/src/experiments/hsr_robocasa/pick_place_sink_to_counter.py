"""
RoboCasa's PickPlaceSinkToCounter, performed by the HSR in MuJoCo: pick the food from
the sink and place it on the container on the counter beside the sink.

Run it with::

    python -m experiments.hsr_robocasa.pick_place_sink_to_counter [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceIntoContainerTask

# %% the task


@dataclass(kw_only=True)
class PickPlaceSinkToCounter(HSRPickPlaceIntoContainerTask):
    """
    Pick the food from the sink and place it on the container RoboCasa puts on the
    counter beside the sink.
    """

    grasp_pitch: float = np.pi / 3
    """
    As :attr:`HSRPickPlaceTask.grasp_pitch`, steep enough that the arm passes above
    the counter's front edge while the hand reaches down into the basin.
    """


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = PickPlaceSinkToCounter(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"PickPlaceSinkToCounter, seed {seed}: {'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
