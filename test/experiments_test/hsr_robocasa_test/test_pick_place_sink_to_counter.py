"""
Tests of :class:`~experiments.hsr_robocasa.pick_place_sink_to_counter.PickPlaceSinkToCounter`:
the container it sets the food down on, where it lets the food go and how high it lifts
the food out of the sink.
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

from experiments.hsr_robocasa.pick_place_sink_to_counter import (
    PickPlaceSinkToCounter,
)
from experiments.hsr_robocasa.robocasa_task import TaskObject

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def sink_to_counter() -> PickPlaceSinkToCounter:
    """
    The task for one seed.
    """
    return PickPlaceSinkToCounter(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(sink_to_counter) -> World:
    """
    The kitchen RoboCasa composed for :func:`sink_to_counter`, with the HSR at its
    start.
    """
    return sink_to_counter.build_simulated_world()


# %% the outcome


def test_robocasa_does_not_count_the_food_on_the_container_at_the_start(
    sink_to_counter, world
):
    assert not sink_to_counter.is_successful(world=world)


# %% where the food is let go


def test_the_container_is_the_one_robocasa_puts_on_the_counter(sink_to_counter, world):
    container = sink_to_counter.container

    assert container.name.name == TaskObject.CONTAINER


def test_the_food_is_let_go_where_robocasa_counts_it_in_the_container(
    sink_to_counter, world
):
    """
    RoboCasa counts the food in the container while it lies closer to the container's
    origin, across the floor, than 0.7 of the container's horizontal radius.
    """
    [container] = [
        model
        for model in sink_to_counter.environment.objects.values()
        if model.root_body == TaskObject.CONTAINER
    ]
    container_origin = sink_to_counter.container.global_pose.position.to_np()[:2]

    goal = sink_to_counter.goal_pose(world=world).position.to_np()[:2]

    assert np.linalg.norm(goal - container_origin) < 0.7 * container.horizontal_radius


def test_the_food_is_let_go_above_the_container(sink_to_counter, world):
    container_top = sink_to_counter.extent(body=sink_to_counter.container).max_z
    food_bottom_below_origin = (
        sink_to_counter.moved_object.collision.bounding_box_collection_in_frame(
            reference_frame=sink_to_counter.moved_object
        )
        .bounding_box()
        .min_z
    )

    goal = sink_to_counter.goal_pose(world=world)

    assert float(goal.position.z) + food_bottom_below_origin > container_top


# %% taking the food out of the sink


def test_the_food_is_lifted_clear_of_the_sink_before_it_is_carried(sink_to_counter):
    """
    The sink's basin is sunk into the counter, so the food leaves it only once its
    lowest point rises above the counter.
    """
    food_bottom = sink_to_counter.extent(body=sink_to_counter.moved_object).min_z
    counter_top = sink_to_counter.extent(body=sink_to_counter.container).min_z

    assert food_bottom + sink_to_counter.lift_distance() > counter_top
