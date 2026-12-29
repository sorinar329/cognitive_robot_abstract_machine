"""
Tests of :class:`PackDessert`: how the hand comes down beside the box, and where it lets
the dessert go in it.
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
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

from experiments.hsr_robocasa.pack_dessert import PackDessert

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def pack_dessert() -> PackDessert:
    """
    The task for a seed whose dessert lies closer to the box than the open hand reaches.
    """
    return PackDessert(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(pack_dessert) -> World:
    """
    The kitchen RoboCasa composed for :func:`pack_dessert`, with the HSR at its start.
    """
    return pack_dessert.build_simulated_world()


@pytest.fixture(scope="module")
def released_dessert(pack_dessert, world) -> VolumetricBoundingBox:
    """
    The box around the dessert where the HSR lets it go, in the box's own frame.
    """
    dessert = pack_dessert.moved_object
    container_T_dessert = world.transform(
        spatial_object=pack_dessert.goal_pose(world=world),
        target_frame=pack_dessert.container,
    ).to_np()
    box = dessert.collision.bounding_box_collection_in_frame(
        reference_frame=dessert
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
    placed = (corners @ container_T_dessert.T)[:, :3]
    min_x, min_y, min_z = placed.min(axis=0)
    max_x, max_y, max_z = placed.max(axis=0)
    return VolumetricBoundingBox(
        min_x=min_x,
        min_y=min_y,
        min_z=min_z,
        max_x=max_x,
        max_y=max_y,
        max_z=max_z,
        origin=pack_dessert.container.global_pose.to_coordinate_change(),
    )


# %% the outcome


def test_robocasa_does_not_count_the_dessert_as_packed_at_the_start(
    pack_dessert, world
):
    assert not pack_dessert.is_successful(world=world)


# %% what is moved where


def test_the_dessert_is_moved_into_the_box_of_the_cooked_food(pack_dessert, world):
    objects = pack_dessert.environment.objects

    assert pack_dessert.moved_object.name.name == objects["dessert"].root_body
    assert (
        pack_dessert.container.name.name == objects["cooked_food_container"].root_body
    )


# %% the grasp


def test_the_open_hand_comes_down_beside_the_box_and_around_the_dessert(
    pack_dessert, world
):
    """
    The dessert of this seed lies to the left of the box, along the kitchen's x-axis.
    """
    grasp = pack_dessert.grasp(graspable=pack_dessert.graspable_in(world=world))
    hand = float(grasp.world_T_grasp.position.x)
    container = pack_dessert.extent(body=pack_dessert.container)
    dessert = pack_dessert.extent(body=pack_dessert.moved_object)
    [arm] = pack_dessert.robot_in(world=world).all_arms
    between_fingertips = arm.end_effector.separation_when_open

    assert (dessert.min_x + dessert.max_x) / 2 + pack_dessert.open_hand_reach > (
        container.min_x
    )
    assert np.isclose(hand + pack_dessert.open_hand_reach, container.min_x)
    assert hand - between_fingertips / 2 < dessert.min_x
    assert dessert.max_x < hand + between_fingertips / 2


def test_the_hand_comes_down_around_a_dessert_in_front_of_the_box():
    """
    The box of this seed begins beyond the dessert, so the hand does not reach it.
    """
    task = PackDessert(seed=6, headless=True)
    world = task.build_simulated_world()
    dessert = task.extent_along_heading(body=task.moved_object, world=world)
    container = task.extent_along_heading(body=task.container, world=world)

    grasp = task.grasp(graspable=task.graspable_in(world=world)).world_T_grasp

    assert dessert.farthest < container.nearest
    assert float(grasp.position.x) == pytest.approx(
        float(task.extent(body=task.moved_object).center.x)
    )


def test_a_flat_dessert_is_taken_above_its_middle():
    """
    The marshmallow of this seed is 3 cm high; at its middle the fingertips of the
    pitched hand would run into the counter.
    """
    task = PackDessert(seed=2, headless=True)
    world = task.build_simulated_world()
    marshmallow = task.extent(body=task.moved_object)
    middle = float(marshmallow.center.z)

    height = float(
        task.grasp(graspable=task.graspable_in(world=world)).world_T_grasp.position.z
    )

    assert middle < task.counter_height + task.lowest_grasp_height
    assert height == pytest.approx(task.counter_height + task.lowest_grasp_height)
    assert height < float(marshmallow.max_z)


# %% where the dessert is let go


def test_the_dessert_is_let_go_beside_the_cooked_food(
    pack_dessert, world, released_dessert
):
    """
    A dessert let go over the cooked food ends up on it, where it does not touch the
    box.
    """
    cooked_food = pack_dessert.cooked_food_box()

    assert (
        released_dessert.max_x < cooked_food.min_x
        or cooked_food.max_x < released_dessert.min_x
        or released_dessert.max_y < cooked_food.min_y
        or cooked_food.max_y < released_dessert.min_y
    )


def test_the_dessert_is_let_go_inside_the_rim_of_the_box(
    pack_dessert, world, released_dessert
):
    container = pack_dessert.container_box()

    assert container.min_x < released_dessert.min_x
    assert released_dessert.max_x < container.max_x
    assert container.min_y < released_dessert.min_y
    assert released_dessert.max_y < container.max_y


def test_the_dessert_is_let_go_where_robocasa_counts_it_as_in_the_box(
    pack_dessert, world
):
    """
    RoboCasa counts an object as in a container up to 0.7 of the container's horizontal
    radius from its middle.
    """
    radius = pack_dessert.environment.objects["cooked_food_container"].horizontal_radius
    goal = pack_dessert.goal_pose(world=world).position.to_np()[:2]
    middle = pack_dessert.container.global_pose.position.to_np()[:2]

    assert np.linalg.norm(goal - middle) < 0.7 * radius


# %% carrying the dessert


def test_the_dessert_is_carried_above_the_box_and_what_is_in_it(pack_dessert, world):
    lifted_bottom = (
        pack_dessert.extent(body=pack_dessert.moved_object).min_z
        + pack_dessert.lift_distance()
    )

    highest_in_way = max(
        pack_dessert.extent(body=pack_dessert.container).max_z,
        pack_dessert.extent(body=pack_dessert.cooked_food).max_z,
    )

    assert float(lifted_bottom) == pytest.approx(
        float(highest_in_way) + pack_dessert.carrying_clearance
    )


def test_the_dessert_is_lowered_from_the_height_it_is_carried_at(pack_dessert, world):
    """
    Raised any further over the box, the arm lift runs into its upper limit.
    """
    carried_height = (
        float(pack_dessert.moved_object.global_pose.position.z)
        + pack_dessert.lift_distance()
    )
    goal_height = float(pack_dessert.goal_pose(world=world).position.z)

    assert goal_height + pack_dessert.release_descent(world=world) == pytest.approx(
        carried_height
    )
