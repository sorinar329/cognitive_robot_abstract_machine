"""
Tests of :class:`PickPlaceCounterToSink`: how the hand takes the object and where it
lets the object go.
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
from semantic_digital_twin.world_description.contact import (
    ContactParameters,
    ContactStiffness,
)

from experiments.hsr_robocasa.pick_place_counter_to_sink import PickPlaceCounterToSink
from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceTask

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def counter_to_sink() -> PickPlaceCounterToSink:
    """
    The task for one seed.
    """
    return PickPlaceCounterToSink(seed=1, headless=True)


@pytest.fixture(scope="module")
def world(counter_to_sink) -> World:
    """
    The kitchen RoboCasa composed for :func:`counter_to_sink`, with the HSR at its
    start.
    """
    return counter_to_sink.build_simulated_world()


# %% the outcome


def test_robocasa_does_not_count_the_object_in_the_sink_at_the_start(
    counter_to_sink, world
):
    assert not counter_to_sink.is_successful(world=world)


# %% the grasp


def test_the_hand_comes_down_onto_the_object_steeper_than_the_shared_default(
    counter_to_sink,
):
    """
    Small objects on the counter, such as a salt shaker, slip out of a grasp pitched by
    the shared default as they are lifted.
    """
    assert counter_to_sink.grasp_pitch > HSRPickPlaceTask.grasp_pitch


def test_the_fingertips_do_not_sink_into_a_light_object(counter_to_sink, world):
    """
    An object of a few grams, such as a garlic, wedges itself onto a fingertip that
    sinks into it, and leaves with the hand.
    """
    [arm] = counter_to_sink.robot_in(world=world).all_arms
    contacts = [
        shape.get_simulator_property_of_type(property_type=ContactParameters)
        for fingertip in arm.end_effector.fingertips.both
        for shape in fingertip.collision
    ]

    assert (
        counter_to_sink.fingertip_stiffness.time_constant
        < ContactStiffness().time_constant
    )
    assert contacts
    assert all(
        contact.stiffness == counter_to_sink.fingertip_stiffness for contact in contacts
    )


# %% where the object is let go


def test_the_object_is_let_go_inside_the_sink_as_robocasa_measures_it(
    counter_to_sink, world
):
    """
    RoboCasa counts the object in the sink while its origin lies in the interior of one
    of the sink's basins, the box each basin's interior sites span.
    """
    goal = counter_to_sink.goal_pose(world=world).position.to_np()[:3]
    basins = counter_to_sink.environment.sink.get_int_sites(relative=False).values()

    coordinates_in_each_basin = [
        np.linalg.solve(
            np.array([x_corner - origin, y_corner - origin, z_corner - origin]).T,
            goal - origin,
        )
        for origin, x_corner, y_corner, z_corner in basins
    ]

    assert any(
        np.all((coordinates >= 0.0) & (coordinates <= 1.0))
        for coordinates in coordinates_in_each_basin
    )
