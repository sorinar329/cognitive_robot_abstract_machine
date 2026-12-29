"""
Tests of :class:`PickPlaceCounterToStandMixer`: how the food is carried around the stand
mixer and where it is let go so that it falls into the bowl.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from semantic_digital_twin.world import World

from experiments.hsr_robocasa.pick_place_counter_to_stand_mixer import (
    PickPlaceCounterToStandMixer,
)

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def counter_to_mixer() -> PickPlaceCounterToStandMixer:
    """
    The task for a seed whose food lies beside the side the mixer's head tilts to.
    """
    return PickPlaceCounterToStandMixer(seed=2, headless=True)


@pytest.fixture(scope="module")
def world(counter_to_mixer) -> World:
    """
    The kitchen RoboCasa composed for :func:`counter_to_mixer`, with the HSR at its
    start.
    """
    return counter_to_mixer.build_simulated_world()


# %% the outcome


def test_robocasa_does_not_count_the_food_in_the_bowl_at_the_start(
    counter_to_mixer, world
):
    assert not counter_to_mixer.is_successful(world=world)


# %% the grasp


def test_the_open_hand_comes_down_beside_the_stand_and_around_the_food(
    counter_to_mixer, world
):
    """
    The food of this seed lies to the right of the mixer, along the kitchen's x-axis.
    """
    grasp = counter_to_mixer.grasp(graspable=counter_to_mixer.graspable_in(world=world))
    hand = float(grasp.world_T_grasp.position.x)
    food = counter_to_mixer.extent(body=counter_to_mixer.moved_object)
    [stand, _] = counter_to_mixer.boxes_beside_object(world=world)
    [arm] = counter_to_mixer.robot_in(world=world).all_arms
    between_fingertips = arm.end_effector.separation_when_open

    assert hand - counter_to_mixer.open_hand_reach >= float(stand.max_x) - 1e-6
    assert hand - between_fingertips / 2 < food.min_x
    assert food.max_x < hand + between_fingertips / 2


# %% where the food is let go


def test_the_food_is_let_go_over_the_middle_of_the_bowl(counter_to_mixer, world):
    """
    RoboCasa's interior sites span the box around the bowl's inside.
    """
    [(origin, x_corner, y_corner, _)] = (
        counter_to_mixer.environment.stand_mixer.get_int_sites(relative=False).values()
    )
    goal = counter_to_mixer.goal_pose(world=world).position.to_np()[:2]

    assert goal == pytest.approx(((x_corner + y_corner) / 2)[:2], abs=1e-3)


# %% carrying the food


def test_the_food_is_carried_in_front_of_the_mixer(counter_to_mixer, world):
    """
    The mixer's head, tilted to the side the food lies on, is in the way of a hand that
    moves straight across.
    """
    food = counter_to_mixer.extent_along_heading(
        body=counter_to_mixer.moved_object, world=world
    )
    mixer_front = min(
        counter_to_mixer.extent_along_heading(body=body, world=world).nearest
        for body in counter_to_mixer.mixer_parts_in(world=world)
    )

    carried_front = food.farthest - counter_to_mixer.carrying_retreat(world=world)

    assert food.farthest > mixer_front
    assert carried_front == pytest.approx(
        mixer_front - counter_to_mixer.carrying_clearance
    )


def test_the_food_is_carried_above_the_rim_of_the_bowl(counter_to_mixer, world):
    grasp = counter_to_mixer.grasp(
        graspable=counter_to_mixer.graspable_in(world=world)
    ).world_T_grasp
    raised = (
        counter_to_mixer.carrying_grasp_pose(world=world).position.to_np()
        - grasp.position.to_np()
    )[2]
    food = counter_to_mixer.extent(body=counter_to_mixer.moved_object)
    rim = counter_to_mixer.extent(body=counter_to_mixer.bowl_in(world=world)).max_z

    assert float(food.min_z) + raised > float(rim)
