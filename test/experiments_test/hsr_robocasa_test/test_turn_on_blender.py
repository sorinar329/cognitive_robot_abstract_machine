"""
Tests of :class:`~experiments.hsr_robocasa.turn_on_blender.TurnOnBlender`: where the
HSR's fingers press the blender's power button.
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
from experiments.hsr_robocasa.turn_on_blender import TurnOnBlender

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def blender_task() -> TurnOnBlender:
    """
    The task for seed 0.
    """
    return TurnOnBlender(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(blender_task) -> World:
    """
    The kitchen RoboCasa composed for :func:`blender_task`, with the HSR at its start.
    """
    return blender_task.build_simulated_world()


@pytest.fixture(scope="module")
def placements(blender_task, world) -> list[HandPlacement]:
    """
    Where the hand goes once it reached over the counter.
    """
    return blender_task.hand_placements(
        world=world, fingers=blender_task.closed_fingers_in(world=world)
    )


# %% the button


def test_robocasa_does_not_count_the_blender_on_at_the_start(blender_task, world):
    assert not blender_task.is_successful(world=world)


def test_the_gap_between_the_fingers_stays_in_line_with_the_middle_of_the_button(
    blender_task, world, placements
):
    middle = blender_task.pressed_point(world=world)
    expected = blender_task.across(point=np.array([float(middle.x), float(middle.y)]))

    for placement in placements:
        assert blender_task.across(point=placement.position) == pytest.approx(expected)


def test_the_front_of_the_pressing_fingers_reaches_past_the_button_by_the_press_depth(
    blender_task, world, placements
):
    fingers = blender_task.closed_fingers_in(world=world)
    face = blender_task.nearest_along_heading(box=blender_task.button_in(world=world))
    [pressed] = [
        placement
        for placement in placements
        if placement.touches_the_appliance and placement is not placements[-1]
    ]

    assert float(
        np.dot(pressed.position[:2], blender_task.facing)
    ) + fingers.max_z == pytest.approx(face + blender_task.press_depth)


def test_the_fingers_draw_back_to_where_they_came_in_from_to_release_the_button(
    placements,
):
    assert placements[-1].position == pytest.approx(placements[0].position)
