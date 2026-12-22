"""
Tests of :class:`CheesyBread`: what it moves, and where it lets the cheese go over the
bread.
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
from semantic_digital_twin.world_description.contact import ContactStiffness

from experiments.hsr_robocasa.cheesy_bread import CheesyBread

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def cheesy_bread() -> CheesyBread:
    """
    The task for one seed.
    """
    return CheesyBread(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(cheesy_bread) -> World:
    """
    The kitchen RoboCasa composed for :func:`cheesy_bread`, with the HSR at its start.
    """
    return cheesy_bread.build_simulated_world()


# %% the outcome


def test_robocasa_does_not_count_the_cheese_on_the_bread_at_the_start(
    cheesy_bread, world
):
    assert not cheesy_bread.is_successful(world=world)


# %% the grasp


def test_the_fingertips_do_not_sink_into_the_cheese(cheesy_bread):
    """
    The cheese stays stuck to a fingertip that sinks into it, and leaves with the hand.
    """
    assert (
        cheesy_bread.fingertip_stiffness.time_constant
        < ContactStiffness().time_constant
    )


# %% what is moved where


def test_the_cheese_is_moved_onto_the_bread(cheesy_bread, world):
    objects = cheesy_bread.environment.objects

    assert cheesy_bread.moved_object.name.name == objects["cheese"].root_body
    assert cheesy_bread.container.name.name == objects["bread"].root_body


def test_the_cheese_is_let_go_over_the_bread(cheesy_bread, world):
    bread = cheesy_bread.extent(body=cheesy_bread.container)

    goal = cheesy_bread.goal_pose(world=world).position

    assert bread.min_x < float(goal.x) < bread.max_x
    assert bread.min_y < float(goal.y) < bread.max_y


def test_the_cheese_is_let_go_above_the_bread(cheesy_bread, world):
    cheese_bottom_below_origin = (
        cheesy_bread.moved_object.collision.bounding_box_collection_in_frame(
            reference_frame=cheesy_bread.moved_object
        )
        .bounding_box()
        .min_z
    )

    goal = cheesy_bread.goal_pose(world=world).position

    assert np.isclose(
        float(goal.z) + cheese_bottom_below_origin,
        cheesy_bread.extent(body=cheesy_bread.container).max_z
        + cheesy_bread.release_clearance,
    )
