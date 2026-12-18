"""
Tests of
:class:`~experiments.hsr_robocasa.open_electric_kettle_lid.OpenElectricKettleLid`: where
the HSR's fingertip presses the button that releases the kettle's lid, and the kitchen's
kettle releasing it.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from semantic_digital_twin.world import World

from experiments.hsr_robocasa.fixture_mechanisms import (
    ElectricKettleLidRelease,
    ElectricKettlePart,
)
from experiments.hsr_robocasa.open_electric_kettle_lid import OpenElectricKettleLid
from experiments.hsr_robocasa.pressing import HandPlacement

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def lid_task() -> OpenElectricKettleLid:
    """
    The task for seed 0.
    """
    return OpenElectricKettleLid(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(lid_task) -> World:
    """
    The kitchen RoboCasa composed for :func:`lid_task`, with the HSR at its start.
    """
    return lid_task.build_simulated_world()


@pytest.fixture(scope="module")
def placements(lid_task, world) -> list[HandPlacement]:
    """
    Where the hand goes once it reached over the counter.
    """
    return lid_task.hand_placements(
        world=world, fingers=lid_task.closed_fingers_in(world=world)
    )


# %% the button


def test_robocasa_does_not_count_the_lid_open_at_the_start(lid_task, world):
    assert not lid_task.is_successful(world=world)


def test_the_pressing_fingertip_is_centred_over_the_button(lid_task, world, placements):
    fingertip = lid_task.fingertip_nearer_the_kettle_in(world=world)
    fingertip_middle = (
        placements[1].position + lid_task.hand_axes @ (fingertip.center.to_np()[:3])
    )

    assert fingertip_middle[:2] == pytest.approx(
        lid_task.button_middle_in(world=world)[:2], abs=1e-9
    )


def test_the_pressing_fingertip_reaches_below_the_top_of_the_button(
    lid_task, world, placements
):
    fingertip = lid_task.fingertip_nearer_the_kettle_in(world=world)
    button = lid_task.box_of_part(part=ElectricKettlePart.LID_BUTTON, world=world)

    assert placements[1].position[2] - fingertip.max_x < button.max_z


def test_the_lifted_hand_draws_back_towards_the_hsr(lid_task, placements):
    lifted, drawn_back = placements[-2].position, placements[-1].position

    assert float(np.dot(lifted[:2] - drawn_back[:2], lid_task.facing)) == (
        pytest.approx(lid_task.retreat_distance)
    )


# %% the kitchen's kettle


def test_the_kitchens_kettle_releases_its_lid(lid_task, world):
    [mechanism] = lid_task.fixture_mechanisms_in(world=world)

    assert isinstance(mechanism, ElectricKettleLidRelease)
    assert mechanism.lid_hinge.name.name == (
        f"{lid_task.appliance.naming_prefix}{ElectricKettlePart.LID_JOINT}"
    )
