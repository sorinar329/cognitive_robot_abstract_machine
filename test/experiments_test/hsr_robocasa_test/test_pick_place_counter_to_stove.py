"""
Tests of :class:`PickPlaceCounterToStove`: where it lets the food go over the pan on the
stove, and where the HSR stands before the oven door.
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

from experiments.hsr_robocasa.robocasa_task import FixtureReference
from experiments.hsr_robocasa.pick_place_counter_to_stove import (
    PickPlaceCounterToStove,
)

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def counter_to_stove() -> PickPlaceCounterToStove:
    """
    The task for one seed.
    """
    return PickPlaceCounterToStove(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(counter_to_stove) -> World:
    """
    The kitchen RoboCasa composed for :func:`counter_to_stove`, with the HSR at its
    start.
    """
    return counter_to_stove.build_simulated_world()


# %% the outcome


def test_robocasa_does_not_count_the_food_in_the_pan_at_the_start(
    counter_to_stove, world
):
    assert not counter_to_stove.is_successful(world=world)


# %% where the food is let go


def test_the_food_is_let_go_where_robocasa_counts_it_in_the_pan(
    counter_to_stove, world
):
    """
    RoboCasa counts the food in the pan while it lies within 7 cm of the pan's origin,
    across the floor, a distance its success check states as a number of its own.
    """
    pan_origin = counter_to_stove.container.global_pose.position.to_np()[:2]

    goal = counter_to_stove.goal_pose(world=world).position.to_np()[:2]

    assert np.linalg.norm(goal - pan_origin) < 0.07


def test_the_food_is_let_go_above_the_pan_and_its_handle(counter_to_stove, world):
    """
    The pan's geometry lies on a body the pan's root carries, not on the root itself.
    """
    pan_top = max(
        body.collision.bounding_box_collection_in_frame(reference_frame=world.root)
        .bounding_box()
        .max_z
        for body in world.get_kinematic_structure_entities_of_branch(
            root=counter_to_stove.container
        )
        if body.has_collision()
    )
    food_bottom_below_origin = (
        counter_to_stove.moved_object.collision.bounding_box_collection_in_frame(
            reference_frame=counter_to_stove.moved_object
        )
        .bounding_box()
        .min_z
    )

    goal = counter_to_stove.goal_pose(world=world)

    assert float(goal.position.z) + food_bottom_below_origin > pan_top


# %% where the HSR stands


def test_the_hsr_starts_with_its_base_clear_of_the_oven_door(counter_to_stove, world):
    """
    The oven door under the stove stands out further than the counters beside it.
    """
    stove = counter_to_stove.task.referenced_fixtures[FixtureReference.STOVE]
    stove_front = min(
        counter_to_stove.extent_along_heading(body=body, world=world).nearest
        for body in world.get_kinematic_structure_entities_of_branch(root=stove)
        if body.has_collision()
    )
    base = counter_to_stove.robot_in(world=world).mobile_base.root

    base_front = counter_to_stove.extent_along_heading(body=base, world=world).farthest

    assert base_front <= stove_front - counter_to_stove.base_clearance + 1e-6
