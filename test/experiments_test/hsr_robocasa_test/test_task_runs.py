"""
Tests of :mod:`experiments.hsr_robocasa.task_registry` and
:mod:`experiments.hsr_robocasa.task_runs`: which tasks a robot can run, and the record
each run leaves.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from coraplex.demonstrations import DemonstrationOutcome
from coraplex.plans.executors import PlanOutcome
from coraplex.plans.failures import MotionExceededSimulationTimeLimit
from semantic_digital_twin.world import World

from experiments.hsr_robocasa.exceptions import UnknownRunnableTaskError
from experiments.hsr_robocasa.open_drawer import OpenDrawer
from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask
from experiments.hsr_robocasa.task_registry import RunnableTasks
from experiments.hsr_robocasa.task_runs import (
    RunArchive,
    RunFolder,
    RunOutcome,
    RunRecord,
    SourceVersion,
    TaskRun,
)
from experiments.robocasa_benchmark.robots import HSRRoboCasaRobot

from .test_robocasa_task import TaskThatOnlyParksTheArm

# %% the registry


@pytest.fixture(scope="module")
def runnable_tasks() -> RunnableTasks:
    """
    The tasks found in :mod:`experiments.hsr_robocasa`.
    """
    return RunnableTasks.from_package()


def test_the_hsr_runs_open_drawer_by_robocasas_name_for_it(runnable_tasks):
    assert (
        runnable_tasks.task_type(
            robot_name=HSRRoboCasaRobot.__name__, task_name=OpenDrawer.task_name
        )
        is OpenDrawer
    )


def test_only_concrete_tasks_of_the_package_are_runnable(runnable_tasks):
    assert HSRRoboCasaTask not in runnable_tasks.task_types
    assert TaskThatOnlyParksTheArm not in runnable_tasks.task_types


def test_a_task_without_a_plan_is_not_runnable(runnable_tasks):
    with pytest.raises(UnknownRunnableTaskError):
        runnable_tasks.task_type(
            robot_name=HSRRoboCasaRobot.__name__, task_name="MakeCoffee"
        )


# %% records


def record_of(*, task_name: str, seed: int) -> RunRecord:
    """
    :return: The record of a run that has just started.
    """
    return RunRecord(
        robot_name=HSRRoboCasaRobot.__name__,
        task_name=task_name,
        seed=seed,
        floor_standing_height_factor=HSRRoboCasaRobot.floor_standing_height_factor,
        started_at=datetime(2026, 12, 11, 15, 0),
        source_version=SourceVersion(commit="0" * 40, has_uncommitted_changes=False),
    )


def test_a_stored_record_reads_back_equal(tmp_path):
    folder = RunFolder(directory=tmp_path)
    record = record_of(task_name=OpenDrawer.task_name, seed=3)

    folder.save(record=record)

    assert folder.load() == record


def test_the_archive_lists_the_recorded_runs_newest_first(tmp_path):
    archive = RunArchive(directory=tmp_path)
    older = archive.new_folder(task_name=OpenDrawer.task_name, seed=0)
    newer = archive.new_folder(task_name=OpenDrawer.task_name, seed=1)
    archive.new_folder(task_name=OpenDrawer.task_name, seed=2)
    for folder, seed in [(older, 0), (newer, 1)]:
        folder.save(record=record_of(task_name=OpenDrawer.task_name, seed=seed))

    assert [folder.run_id for folder in archive.folders()] == [
        newer.run_id,
        older.run_id,
    ]


def test_a_run_names_the_commit_checked_out():
    directory = Path(__file__).parent

    version = SourceVersion.from_checkout(directory=directory)

    assert (
        version.commit
        == subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=directory,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )


# %% performing a run


def test_a_run_is_recorded_as_running_and_then_with_robocasas_verdict(tmp_path):
    folder = RunFolder(directory=tmp_path)
    outcomes_while_running = []

    @dataclass(kw_only=True)
    class TaskThatSucceedsAtOnce(OpenDrawer):
        """
        A task RoboCasa counts as done without building a kitchen, which notes the
        outcome its run's record holds while the task runs.
        """

        def attempt(self) -> DemonstrationOutcome:
            outcomes_while_running.append(folder.load().outcome)
            return DemonstrationOutcome(world=World(), plan_outcome=PlanOutcome())

        def is_successful(self, *, world: World) -> bool:
            return True

    record = TaskRun(
        task_type=TaskThatSucceedsAtOnce,
        seed=0,
        floor_standing_height_factor=HSRRoboCasaRobot.floor_standing_height_factor,
        folder=folder,
    ).perform()

    assert outcomes_while_running == [RunOutcome.RUNNING]
    assert record.outcome == RunOutcome.SUCCEEDED
    assert folder.load() == record


def test_a_run_whose_plan_failed_is_judged_by_robocasa_on_the_world_it_left(
    tmp_path,
):
    """
    A plan that stopped mid-way still leaves a world for RoboCasa to judge, and the run
    is recorded with that verdict rather than left running.
    """
    left_world = World()
    judged_worlds = []

    @dataclass(kw_only=True)
    class TaskWhosePlanFails(OpenDrawer):
        """
        A task whose plan fails without building a kitchen, and which RoboCasa does not
        count as done.
        """

        def attempt(self) -> DemonstrationOutcome:
            return DemonstrationOutcome(
                world=left_world,
                plan_outcome=PlanOutcome(
                    failure=MotionExceededSimulationTimeLimit(time_limit=timedelta(0))
                ),
            )

        def is_successful(self, *, world: World) -> bool:
            judged_worlds.append(world)
            return False

    record = TaskRun(
        task_type=TaskWhosePlanFails,
        seed=0,
        floor_standing_height_factor=HSRRoboCasaRobot.floor_standing_height_factor,
        folder=RunFolder(directory=tmp_path),
    ).perform()

    assert judged_worlds == [left_world]
    assert record.outcome == RunOutcome.FAILED
