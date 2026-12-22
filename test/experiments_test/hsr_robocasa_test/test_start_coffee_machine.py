"""
Tests of :class:`~experiments.hsr_robocasa.start_coffee_machine.StartCoffeeMachine`:

where the HSR's fingers press the coffee machine's start button, and where they end.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")
    from robocasa.models.fixtures.coffee_machine import CoffeeMachine

from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.pressing import HandPlacement
from experiments.hsr_robocasa.start_coffee_machine import StartCoffeeMachine

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def coffee_task() -> StartCoffeeMachine:
    """
    The task for seed 0.
    """
    return StartCoffeeMachine(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(coffee_task) -> World:
    """
    The kitchen RoboCasa composed for :func:`coffee_task`, with the HSR at its start.
    """
    return coffee_task.build_simulated_world()


@pytest.fixture(scope="module")
def placements(coffee_task, world) -> list[HandPlacement]:
    """
    Where the hand goes once it reached over the counter.
    """
    return coffee_task.hand_placements(
        world=world, fingers=coffee_task.closed_fingers_in(world=world)
    )


# %% the start button


def test_robocasa_does_not_count_the_coffee_machine_started_at_the_start(
    coffee_task, world
):
    assert not coffee_task.is_successful(world=world)


def test_the_front_of_the_pressing_fingers_reaches_past_the_button_by_the_press_depth(
    coffee_task, world, placements
):
    fingers = coffee_task.closed_fingers_in(world=world)
    face = coffee_task.nearest_along_heading(box=coffee_task.button_in(world=world))
    [pressed] = [
        placement
        for placement in placements
        if placement.touches_the_appliance and placement is not placements[-2]
    ]

    assert float(
        np.dot(pressed.position[:2], coffee_task.facing)
    ) + fingers.max_z == pytest.approx(face + coffee_task.press_depth)


def test_a_press_that_ends_within_its_tolerance_still_reaches_the_button(coffee_task):
    assert coffee_task.press_depth > MoveManipulatorAction.position_threshold


def test_the_hand_ends_farther_from_the_button_than_robocasa_asks(
    coffee_task, world, placements
):
    middle = coffee_task.pressed_point(world=world)
    button = np.array([float(middle.x), float(middle.y), float(middle.z)])
    required = (
        inspect.signature(CoffeeMachine.gripper_button_far).parameters["th"].default
    )

    assert np.linalg.norm(placements[-1].position - button) > required


def test_the_fingers_press_one_above_the_other(coffee_task, world, placements):
    world_T_hand = coffee_task.pressing_hand_pose(
        position=placements[1].position, world=world
    ).to_np()

    assert world_T_hand[:3, 1] == pytest.approx([0.0, 0.0, -1.0])
