"""
Tests of :class:`~experiments.hsr_robocasa.robocasa_task.HSRRoboCasaTask`: the kitchen
it lowers and where it stands the HSR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.plan_transformations import WatchThatTheGraspHoldsItsObject
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.adapters.robocasa_dataset.layout import (
    RoboCasaLayout,
    RoboCasaLayoutKey,
)
from semantic_digital_twin.adapters.robocasa_dataset.loader import (
    RoboCasaDatasetLoader,
)
from semantic_digital_twin.adapters.robocasa_dataset.semantics import (
    RoboCasaKitchenApplianceCategory,
)
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask

# %% a task that only stands the HSR in the kitchen


@dataclass(kw_only=True)
class TaskThatOnlyParksTheArm(HSRRoboCasaTask):
    """
    RoboCasa's PickPlaceCounterToSink kitchen, in which the HSR only parks its arm.
    """

    @classproperty
    def task_name(cls) -> str:
        return "PickPlaceCounterToSink"

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        robot = context.require_extension(extension_type=RobotAccess).robot
        statechart = Statechart(context=context)
        statechart.add_node(node=ParkArmsAction(arms=robot.all_arms))
        return statechart


# %% how the plans are adapted to physics


def test_the_hsr_tasks_do_not_watch_their_grasps():
    """
    The grasp watch reads the gap between the HSR's spring fingertips too narrow, so the
    HSR's tasks leave it out of the plan adaptations.
    """
    task = TaskThatOnlyParksTheArm()

    assert not any(
        isinstance(adaptation, WatchThatTheGraspHoldsItsObject)
        for adaptation in task.plan_adaptations
    )


# %% the lowered kitchen


@pytest.mark.parametrize("floor_standing_height_factor", [0.5, 0.75])
def test_the_counters_stand_lowered_by_the_floor_standing_height_factor(
    floor_standing_height_factor,
):
    task = TaskThatOnlyParksTheArm(
        floor_standing_height_factor=floor_standing_height_factor
    )
    layout = RoboCasaLayout.from_layout_type(layout=task.layout)

    updates = task.fixture_updates

    assert {
        fixture.name: updates[fixture.name][RoboCasaLayoutKey.SIZE][2]
        for fixture in layout.floor_standing_fixtures
        if fixture.category == RoboCasaKitchenApplianceCategory.COUNTER
    } == pytest.approx(
        {
            fixture.name: fixture.size.z * floor_standing_height_factor
            for fixture in layout.floor_standing_fixtures
            if fixture.category == RoboCasaKitchenApplianceCategory.COUNTER
        }
    )


# %% where the HSR stands


@pytest.fixture(scope="module")
def task() -> TaskThatOnlyParksTheArm:
    """
    The task, skipping where RoboCasa's assets are missing.
    """
    if not RoboCasaDatasetLoader().directory.exists():
        pytest.skip("RoboCasa assets not downloaded")
    return TaskThatOnlyParksTheArm(headless=True)


@pytest.fixture(scope="module")
def world(task) -> World:
    """
    The kitchen RoboCasa composed for :func:`task`, with the HSR standing in it.
    """
    return task.build_simulated_world()


def test_the_hsr_stands_its_base_clearance_before_the_fixture_it_faces(task, world):
    robot = task.robot_in(world=world)

    fixture_front = task.extent_along_heading(
        body=task.faced_fixture, world=world
    ).nearest
    base_front = task.extent_along_heading(
        body=robot.mobile_base.root, world=world
    ).farthest

    assert fixture_front - base_front == pytest.approx(task.base_clearance, abs=1e-3)


def test_the_hsr_faces_the_way_robocasa_faces_its_robot(task, world):
    robot = task.robot_in(world=world)
    world_T_robot = robot.root.global_pose.to_np()

    assert np.arctan2(world_T_robot[1, 0], world_T_robot[0, 0]) == pytest.approx(
        task.heading, abs=1e-6
    )
