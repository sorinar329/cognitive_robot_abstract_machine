"""
Tests of :class:`OpenBlenderLid`: how the HSR takes the lid by its knob and where on the
counter it sets the lid down.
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
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox

from experiments.hsr_robocasa.open_blender_lid import OpenBlenderLid

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def open_blender_lid() -> OpenBlenderLid:
    """
    The task for one seed.
    """
    return OpenBlenderLid(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(open_blender_lid) -> World:
    """
    The kitchen RoboCasa composed for :func:`open_blender_lid`, with the HSR at its
    start.
    """
    return open_blender_lid.build_simulated_world()


@pytest.fixture
def set_down_lid(open_blender_lid, world) -> Iterator[VolumetricBoundingBox]:
    """
    The box around the lid while it lies on the counter below where the HSR lets it go;
    the lid is back on the blender afterwards.
    """
    lid = open_blender_lid.moved_object
    on_the_blender = lid.global_transform
    lid.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=-open_blender_lid.release_clearance, reference_frame=world.root
        )
        @ open_blender_lid.goal_pose(world=world).to_coordinate_change()
    )
    yield open_blender_lid.extent(body=lid)
    lid.parent_connection.origin = on_the_blender


# %% the outcome


def test_robocasa_does_not_count_the_lid_on_the_blender_as_taken_off(
    open_blender_lid, world
):
    assert not open_blender_lid.is_successful(world=world)


def test_robocasa_counts_the_lid_as_taken_off_where_the_hsr_sets_it_down(
    open_blender_lid, world, set_down_lid
):
    assert open_blender_lid.is_successful(world=world)


# %% the grasp


def test_the_level_hand_closes_on_the_knob_without_touching_the_disc_below_it(
    open_blender_lid, world
):
    grasp = open_blender_lid.grasp(
        graspable=open_blender_lid.graspable_in(world=world)
    ).world_T_grasp
    disc, *_, knob = open_blender_lid.lid_boxes_in(world=world)
    [arm] = open_blender_lid.robot_in(world=world).all_arms
    hand_half_height = max(
        float(
            fingertip.collision.bounding_box_collection_in_frame(
                reference_frame=arm.end_effector.tool_frame
            )
            .bounding_box()
            .depth
        )
        / 2
        for fingertip in arm.end_effector.fingertips.both
    )

    assert np.allclose(grasp.to_np()[:3, 0], [*open_blender_lid.facing, 0.0])
    assert knob.min_z < grasp.position.z < knob.max_z
    assert float(grasp.position.z) - hand_half_height > disc.max_z


def test_the_fingers_close_to_the_width_of_the_knob_not_of_the_whole_lid(
    open_blender_lid, world
):
    """
    The fingers close along the kitchen's x-axis.
    """
    grasp = open_blender_lid.grasp(graspable=open_blender_lid.graspable_in(world=world))
    knob = open_blender_lid.lid_boxes_in(world=world)[-1]

    assert np.isclose(grasp.width_along_closing_axis, float(knob.max_x - knob.min_x))


# %% where the lid is set down


def test_the_lid_is_set_down_clear_of_everything_else_on_the_counter(
    open_blender_lid, world, set_down_lid
):
    lid = open_blender_lid.moved_object
    counter = open_blender_lid.faced_fixture
    robot = open_blender_lid.robot_in(world=world)
    own_bodies = {
        lid,
        counter,
        *world.get_kinematic_structure_entities_of_branch(root=robot.root),
    }
    overlapping = []
    for body in world.bodies:
        if body in own_bodies or not body.has_collision():
            continue
        box = body.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        if (
            box.min_x < set_down_lid.max_x
            and set_down_lid.min_x < box.max_x
            and box.min_y < set_down_lid.max_y
            and set_down_lid.min_y < box.max_y
            and box.min_z < set_down_lid.max_z
            and set_down_lid.min_z < box.max_z
        ):
            overlapping.append(body.name.name)

    assert overlapping == []


def test_the_open_hand_has_room_beside_the_blender_where_it_lets_the_lid_go(
    open_blender_lid, world
):
    """
    The blender stands to the left of where this seed's lid is set down, along the
    kitchen's x-axis.
    """
    blender = open_blender_lid.extent(body=open_blender_lid.blender_in(world=world))
    goal = open_blender_lid.goal_pose(world=world).position

    assert float(goal.x) - open_blender_lid.open_hand_reach > blender.max_x
