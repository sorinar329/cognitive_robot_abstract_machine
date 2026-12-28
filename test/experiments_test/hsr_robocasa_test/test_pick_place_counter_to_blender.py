"""
Tests of :class:`PickPlaceCounterToBlender`: how the fruit is turned and where it is let
go so that it falls into the blender's jug.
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

from experiments.hsr_robocasa.pick_place_counter_to_blender import (
    PickPlaceCounterToBlender,
)

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def counter_to_blender() -> PickPlaceCounterToBlender:
    """
    The task for a seed whose fruit, a banana, is longer than the jug is wide.
    """
    return PickPlaceCounterToBlender(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(counter_to_blender) -> World:
    """
    The kitchen RoboCasa composed for :func:`counter_to_blender`, with the HSR at its
    start.
    """
    return counter_to_blender.build_simulated_world()


@pytest.fixture(scope="module")
def released_corners(counter_to_blender, world) -> np.ndarray:
    """
    The corners of the fruit's own bounding box where the HSR lets it go, one per row,
    in the kitchen's frame.
    """
    fruit = counter_to_blender.moved_object
    box = fruit.collision.bounding_box_collection_in_frame(
        reference_frame=fruit
    ).bounding_box()
    corners = np.array(
        [
            [x, y, z, 1.0]
            for x in (box.min_x, box.max_x)
            for y in (box.min_y, box.max_y)
            for z in (box.min_z, box.max_z)
        ],
        dtype=float,
    )
    world_T_fruit = counter_to_blender.goal_pose(world=world).to_np()
    return (corners @ world_T_fruit.T)[:, :3]


# %% the outcome


def test_robocasa_does_not_count_the_fruit_in_the_blender_at_the_start(
    counter_to_blender, world
):
    assert not counter_to_blender.is_successful(world=world)


# %% the grasp


def test_the_open_hand_comes_down_beside_the_blender_and_around_the_fruit(
    counter_to_blender, world
):
    """
    The banana of this seed lies to the left of the blender, along the kitchen's x-axis,
    closer than the open hand reaches.
    """
    grasp = counter_to_blender.grasp(
        graspable=counter_to_blender.graspable_in(world=world)
    )
    hand = float(grasp.world_T_grasp.position.x)
    blender = counter_to_blender.extent(body=counter_to_blender.blender_in(world=world))
    fruit = counter_to_blender.extent(body=counter_to_blender.moved_object)
    reach = counter_to_blender.open_hand_reach
    [arm] = counter_to_blender.robot_in(world=world).all_arms
    between_fingertips = arm.end_effector.separation_when_open

    assert (fruit.min_x + fruit.max_x) / 2 + reach > blender.min_x
    assert np.isclose(hand + reach, blender.min_x)
    assert hand - between_fingertips / 2 < fruit.min_x
    assert fruit.max_x < hand + between_fingertips / 2


# %% where the fruit is let go


def test_a_long_fruit_reaches_into_the_jug_when_the_hand_above_it_lets_go(
    counter_to_blender, world, released_corners
):
    """
    A long fruit let go above the rim topples and gets stuck across the jug.
    """
    rim = counter_to_blender.extent(body=counter_to_blender.jug_in(world=world)).max_z
    hand = counter_to_blender.release_grasp_pose(world=world).position

    assert released_corners[:, 2].min() < rim
    assert np.isclose(float(hand.z), rim + counter_to_blender.release_clearance)


def test_a_fruit_longer_than_the_jug_is_wide_is_let_go_upright_enough_to_fall_in(
    counter_to_blender, released_corners
):
    """
    RoboCasa's interior sites span the box around the jug's inside.
    """
    [(origin, x_corner, y_corner, _)] = (
        counter_to_blender.environment.blender.get_int_sites(relative=False).values()
    )
    inside_width = min(
        np.linalg.norm(x_corner - origin), np.linalg.norm(y_corner - origin)
    )
    fruit = counter_to_blender.extent(body=counter_to_blender.moved_object)

    assert max(fruit.width, fruit.depth) > inside_width
    assert np.ptp(released_corners[:, :2], axis=0).max() < inside_width


# %% carrying the fruit


def test_the_fruit_is_carried_above_the_rim_of_the_jug(
    counter_to_blender, world, released_corners
):
    """
    The HSR drives sideways up to the blender, whose jug stands higher than the fruit is
    lifted off the counter.
    """
    rim = counter_to_blender.extent(body=counter_to_blender.jug_in(world=world)).max_z
    carrying = counter_to_blender.carrying_grasp_pose(world=world).to_np()
    release = counter_to_blender.release_grasp_pose(world=world).to_np()
    raised = carrying[2, 3] - release[2, 3]

    assert np.isclose(
        released_corners[:, 2].min() + raised,
        rim + counter_to_blender.carrying_clearance,
    )
    assert np.allclose(carrying[:3, :3], release[:3, :3])
