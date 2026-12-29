"""
Tests of :class:`CloseBlenderLid`: where the HSR lets the lid go over the blender's jug
and how it carries the lid there.
"""

from __future__ import annotations

import numpy as np
import pytest
from typing_extensions import Iterator

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.close_blender_lid import CloseBlenderLid

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def close_blender_lid() -> CloseBlenderLid:
    """
    The task for one seed.
    """
    return CloseBlenderLid(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(close_blender_lid) -> World:
    """
    The kitchen RoboCasa composed for :func:`close_blender_lid`, with the HSR at its
    start.
    """
    return close_blender_lid.build_simulated_world()


@pytest.fixture
def world_with_lid_on_the_jug(close_blender_lid, world) -> Iterator[World]:
    """
    :func:`world` while the lid lies on the jug below where the HSR lets it go; the lid
    is back on the counter afterwards.
    """
    connection = close_blender_lid.moved_object.parent_connection
    on_the_counter = close_blender_lid.moved_object.global_transform
    connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=-close_blender_lid.release_clearance, reference_frame=world.root
        )
        @ close_blender_lid.goal_pose(world=world).to_coordinate_change()
    )
    yield world
    connection.origin = on_the_counter


# %% the outcome


def test_robocasa_does_not_count_the_lid_on_the_counter_as_closing_the_blender(
    close_blender_lid, world
):
    assert not close_blender_lid.is_successful(world=world)


def test_robocasa_counts_the_blender_as_closed_where_the_hsr_puts_the_lid(
    close_blender_lid, world_with_lid_on_the_jug
):
    assert close_blender_lid.is_successful(world=world_with_lid_on_the_jug)


# %% carrying the lid


def test_the_lid_is_raised_above_the_jug_where_it_was_taken_beside_the_blender(
    close_blender_lid, world
):
    """
    The HSR faces along the kitchen's y-axis, so that the lid beside the blender is
    taken and raised at the same x.
    """
    lid = close_blender_lid.moved_object
    carried = close_blender_lid.carrying_pose(world=world).position
    lowest_below_origin = float(
        lid.global_pose.position.z - close_blender_lid.extent(body=lid).min_z
    )
    jug = close_blender_lid.extent(body=close_blender_lid.jug_in(world=world))

    assert np.isclose(float(carried.x), float(lid.global_pose.position.x))
    assert np.isclose(
        float(carried.z) - lowest_below_origin,
        float(jug.max_z) + close_blender_lid.carrying_clearance,
    )


def test_the_lid_comes_down_onto_the_jug_from_the_height_it_is_carried_at(
    close_blender_lid, world
):
    carried = close_blender_lid.carrying_pose(world=world).position
    released = close_blender_lid.goal_pose(world=world).position

    assert np.isclose(
        close_blender_lid.release_descent(world=world), float(carried.z - released.z)
    )
