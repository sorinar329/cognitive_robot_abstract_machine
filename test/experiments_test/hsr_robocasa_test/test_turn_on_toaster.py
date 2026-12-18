"""
Tests of :class:`~experiments.hsr_robocasa.turn_on_toaster.TurnOnToaster`: the lever it
pushes and where the HSR stands to push it.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")
    from robocasa.models.fixtures import FixtureType

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.turn_on_toaster import TurnOnToaster

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def toaster_beside_the_fridge() -> TurnOnToaster:
    """
    The task for the seed whose toaster stands at the end of the counter, beside a
    fridge that stands out further than the counter.
    """
    return TurnOnToaster(seed=1, headless=True)


@pytest.fixture(scope="module")
def world(toaster_beside_the_fridge) -> World:
    """
    The kitchen RoboCasa composed for :func:`toaster_beside_the_fridge`, with the HSR at
    its start.
    """
    return toaster_beside_the_fridge.build_simulated_world()


# %% the lever


def test_robocasa_does_not_count_the_toaster_on_at_the_start(
    toaster_beside_the_fridge, world
):
    assert not toaster_beside_the_fridge.is_successful(world=world)


def test_pushing_the_lever_down_turns_the_toaster_on(toaster_beside_the_fridge, world):
    lever = toaster_beside_the_fridge.lever_in(world=world)
    with world.reset_state_context():
        lever.position = lever.dof.limits.upper.position

        assert toaster_beside_the_fridge.is_successful(world=world)


# %% where the HSR stands


def test_the_hsr_stands_with_its_base_clear_of_the_fridge_beside_the_counter(
    toaster_beside_the_fridge, world
):
    task = toaster_beside_the_fridge
    lever = task.lever_in(world=world)
    tab = task.tab_in(lever=lever, world=world)
    standing_pose = task.standing_pose_facing(
        point=Point3Dimensional(
            x=(tab.min_x + tab.max_x) / 2,
            y=(tab.min_y + tab.max_y) / 2,
            z=tab.max_z,
            reference_frame=world.root,
        ),
        world=world,
    )
    robot = task.robot_in(world=world)
    base = robot.mobile_base.root
    fridge_prefix = task.environment.get_fixture(FixtureType.FRIDGE).naming_prefix
    with world.reset_state_context():
        robot.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=standing_pose.position.x,
                y=standing_pose.position.y,
                yaw=standing_pose.yaw,
                reference_frame=world.root,
            )
        )
        base_box = base.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        fridge_fronts = [
            task.extent_along_heading(body=body, world=world).nearest
            for body in world.bodies
            if body.name.name.startswith(fridge_prefix)
            and body.has_collision()
            and body.collision.bounding_box_collection_in_frame(
                reference_frame=world.root
            )
            .bounding_box()
            .min_z
            < base_box.max_z
        ]
        base_front = task.extent_along_heading(body=base, world=world).farthest

    assert base_front <= min(fridge_fronts)
