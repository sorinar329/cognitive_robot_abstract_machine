"""
RoboCasa's CloseElectricKettleLid, performed by the HSR in MuJoCo: push the kettle's
open lid shut along its arc with the closed fingers.

Run it with::

    python -m experiments.hsr_robocasa.close_electric_kettle_lid [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from typing_extensions import Any

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

from experiments.hsr_robocasa.hinged_part_closing import HSRLidClosingTask
from experiments.hsr_robocasa.turn_on_electric_kettle import ElectricKettlePart

# %% the task


@dataclass(kw_only=True)
class CloseElectricKettleLid(HSRLidClosingTask):
    """
    Push the electric kettle's lid, which stands open above its hinge, shut.
    """

    @property
    def appliance(self) -> Any:
        return self.environment.electric_kettle

    def hinge_in(self, *, world: World) -> ActiveConnection1DOF:
        return world.get_connection_by_name(
            name=f"{self.appliance.naming_prefix}{ElectricKettlePart.LID_JOINT}"
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples its own robot's place with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = CloseElectricKettleLid(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"CloseElectricKettleLid, seed {seed}: {'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
