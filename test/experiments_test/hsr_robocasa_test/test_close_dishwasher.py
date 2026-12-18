"""
Tests of :class:`~experiments.hsr_robocasa.close_dishwasher.CloseDishwasher`: where the
HSR's fingers push the dishwasher's open door shut.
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

from experiments.hsr_robocasa.close_dishwasher import CloseDishwasher
from experiments.hsr_robocasa.pressing import HandPlacement

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def dishwasher_task() -> CloseDishwasher:
    """
    The task for seed 0.
    """
    return CloseDishwasher(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(dishwasher_task) -> World:
    """
    The kitchen RoboCasa composed for :func:`dishwasher_task`, with the HSR at its
    start.
    """
    return dishwasher_task.build_simulated_world()


@pytest.fixture(scope="module")
def placements(dishwasher_task, world) -> list[HandPlacement]:
    """
    Where the hand goes once it is before the door.
    """
    return dishwasher_task.hand_placements(
        world=world, fingers=dishwasher_task.closed_fingers_in(world=world)
    )


# %% the door


def test_robocasa_does_not_count_the_dishwasher_closed_at_the_start(
    dishwasher_task, world
):
    assert not dishwasher_task.is_successful(world=world)


def test_the_fingers_come_in_before_the_open_door_without_touching_it(
    dishwasher_task, world, placements
):
    fingers = dishwasher_task.closed_fingers_in(world=world)
    first_pressed = dishwasher_task.pressed_point(world=world)
    first_pressed_along = float(
        np.dot([float(first_pressed.x), float(first_pressed.y)], dishwasher_task.facing)
    )

    assert not placements[0].touches_the_appliance
    assert float(
        np.dot(placements[0].position[:2], dishwasher_task.facing)
    ) + fingers.max_z == pytest.approx(
        first_pressed_along - dishwasher_task.approach_distance
    )


def test_the_fingers_end_past_the_shut_doors_front_by_the_closing_depth(
    dishwasher_task, world, placements
):
    fingers = dishwasher_task.closed_fingers_in(world=world)
    hinge = dishwasher_task.door_hinge_in(world=world)
    shut_front = dishwasher_task.pushed_point_at(hinge=hinge, opening=0.0, world=world)

    assert float(
        np.dot(placements[-1].position[:2], dishwasher_task.facing)
    ) + fingers.max_z == pytest.approx(
        float(np.dot(shut_front[:2], dishwasher_task.facing))
        + dishwasher_task.closing_depth
    )


def test_the_fingers_push_the_door_shut_turn_by_turn_towards_the_dishwasher(
    dishwasher_task, placements
):
    along = [
        float(np.dot(placement.position[:2], dishwasher_task.facing))
        for placement in placements
    ]

    assert along == sorted(along)
    assert len(placements) == dishwasher_task.push_steps + 1
