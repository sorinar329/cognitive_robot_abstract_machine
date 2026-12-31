"""
Tests of :class:`NavigateKitchen`: where the HSR starts and where it drives.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.navigate_kitchen import NavigateKitchen

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def navigate_kitchen() -> NavigateKitchen:
    """
    The task for a seed that sends the HSR to the stove, which stands out further than
    the counters beside it.
    """
    return NavigateKitchen(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(navigate_kitchen) -> World:
    """
    The kitchen RoboCasa composed for :func:`navigate_kitchen`, with the HSR at its
    start.
    """
    return navigate_kitchen.build_simulated_world()


def distance_to_furniture(
    *, pose: Pose2Dimensional, task: NavigateKitchen, world: World
) -> float:
    """
    :return: How far ``pose`` is in the floor plane from the nearest furniture the base
        could drive into.
    """
    position = np.array([float(pose.x), float(pose.y)])
    distances = []
    for body in task.furniture_beside_base(world=world):
        box = body.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
        low = np.array([box.min_x, box.min_y], dtype=float)
        high = np.array([box.max_x, box.max_y], dtype=float)
        distances.append(np.linalg.norm(np.clip(position, low, high) - position))
    return float(min(distances))


# %% the outcome


def test_robocasa_does_not_count_the_hsr_as_arrived_at_the_start(
    navigate_kitchen, world
):
    assert not navigate_kitchen.is_successful(world=world)


# %% where the HSR stands


def test_the_hsr_drives_to_where_robocasa_counts_it_as_arrived(navigate_kitchen, world):
    """
    RoboCasa counts a robot as arrived within 20 cm of its target, facing the fixture.
    """
    goal = navigate_kitchen.goal_standing_pose(world=world)
    environment = navigate_kitchen.environment

    distance = np.linalg.norm(
        [float(goal.x), float(goal.y)] - environment.target_pos[:2]
    )

    assert distance < 0.2
    assert float(goal.yaw) == pytest.approx(environment.target_ori[2])


def test_the_hsr_starts_and_arrives_clear_of_the_furniture(navigate_kitchen, world):
    """
    RoboCasa puts its own robot closer to the furniture than the HSR's base is wide.
    """
    base_radius = float(
        navigate_kitchen.robot_in(world=world)
        .mobile_base.root.collision.bounding_box_collection_in_frame(
            reference_frame=navigate_kitchen.robot_in(world=world).root
        )
        .bounding_box()
        .max_x
    )
    kept_free = base_radius + navigate_kitchen.base_clearance

    for pose in (
        navigate_kitchen.starting_pose(world=world),
        navigate_kitchen.goal_standing_pose(world=world),
    ):
        assert (
            distance_to_furniture(pose=pose, task=navigate_kitchen, world=world)
            >= kept_free - 1e-6
        )
