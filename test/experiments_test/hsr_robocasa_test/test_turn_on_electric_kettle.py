"""
Tests of
:class:`~experiments.hsr_robocasa.turn_on_electric_kettle.TurnOnElectricKettle`: where
the HSR's fingers press the switch under the kettle's handle.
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

from experiments.hsr_robocasa.pressing import HandPlacement
from experiments.hsr_robocasa.turn_on_electric_kettle import TurnOnElectricKettle

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def kettle_task() -> TurnOnElectricKettle:
    """
    The task for seed 0.
    """
    return TurnOnElectricKettle(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(kettle_task) -> World:
    """
    The kitchen RoboCasa composed for :func:`kettle_task`, with the HSR at its start.
    """
    return kettle_task.build_simulated_world()


@pytest.fixture(scope="module")
def placements(kettle_task, world) -> list[HandPlacement]:
    """
    Where the hand goes once it reached over the counter.
    """
    return kettle_task.hand_placements(
        world=world, fingers=kettle_task.closed_fingers_in(world=world)
    )


# %% the switch


def test_robocasa_does_not_count_the_kettle_on_at_the_start(kettle_task, world):
    assert not kettle_task.is_successful(world=world)


def test_a_finger_lies_across_the_switch_while_the_hand_stays_beside_the_kettle(
    kettle_task, world, placements
):
    sideways = np.array([-kettle_task.facing[1], kettle_task.facing[0]])
    switch = kettle_task.switch_in(world=world)
    switch_across = [
        float(np.dot([x, y], sideways))
        for x in (switch.min_x, switch.max_x)
        for y in (switch.min_y, switch.max_y)
    ]
    fingers = kettle_task.closed_fingers_in(world=world)
    hand_across = float(np.dot(placements[2].position[:2], sideways))
    covered = min(max(switch_across), hand_across + fingers.max_y) - max(
        min(switch_across), hand_across + fingers.min_y
    )

    assert covered > 0.01


def test_the_fingers_press_the_switch_to_the_end_of_its_slide(
    kettle_task, world, placements
):
    slide = kettle_task.switch_slide_in(world=world)
    with world.reset_state_context():
        slide.position = slide.dof.limits.upper.position
        pressed_switch_top = kettle_task.switch_in(world=world).max_z
    fingers = kettle_task.closed_fingers_in(world=world)

    assert placements[2].position[2] - fingers.max_x == pytest.approx(
        pressed_switch_top - kettle_task.press_depth
    )


def test_the_hand_draws_back_to_where_it_came_in_from(placements):
    assert placements[-1].position == pytest.approx(placements[0].position)
