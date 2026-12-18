"""
Tests of :mod:`experiments.robocasa_benchmark.task_attempts`: where each robot stands
with each kitchen task.
"""

from __future__ import annotations

import pytest

from experiments.robocasa_benchmark.exceptions import MissingTaskAttemptError
from experiments.robocasa_benchmark.kitchen_tasks import KitchenTaskCatalogue
from experiments.robocasa_benchmark.robots import HSRRoboCasaRobot, RoboCasaRobot
from experiments.robocasa_benchmark.task_attempts import (
    AttemptStatus,
    TaskAttempt,
    TaskAttemptKey,
    TaskAttempts,
)

# %% the stored attempts


@pytest.fixture(scope="module")
def catalogue() -> KitchenTaskCatalogue:
    return KitchenTaskCatalogue.load()


@pytest.fixture(scope="module")
def attempts() -> TaskAttempts:
    return TaskAttempts.load()


@pytest.mark.parametrize("robot", [HSRRoboCasaRobot()])
def test_the_stored_attempts_record_every_task_for_every_robot(
    attempts, catalogue, robot: RoboCasaRobot
):
    recorded = attempts.attempts_by_robot_name[type(robot).__name__]

    assert sorted(recorded) == [task.name for task in catalogue.tasks]


@pytest.mark.parametrize("robot", [HSRRoboCasaRobot()])
def test_a_task_is_stored_as_not_performable_exactly_when_the_robot_cannot_perform_it(
    attempts, catalogue, robot: RoboCasaRobot
):
    assert attempts.task_names_with_status(
        robot=robot, status=AttemptStatus.NOT_PERFORMABLE
    ) == [
        task.name for task in catalogue.tasks if not task.is_performable_by(robot=robot)
    ]


# %% reading attempts


def test_an_attempt_without_a_note_has_an_empty_note():
    attempt = TaskAttempt.from_json(
        data={
            TaskAttemptKey.STATUS: AttemptStatus.FAILED.value,
            TaskAttemptKey.CODE_REVIEWED_BY_HUMAN: True,
        }
    )

    assert attempt == TaskAttempt(
        status=AttemptStatus.FAILED, code_reviewed_by_human=True
    )


def test_an_attempt_is_looked_up_by_robot_and_task():
    accepted = TaskAttempt(status=AttemptStatus.HUMAN_ACCEPTED, note="watched it")
    attempts = TaskAttempts(
        attempts_by_robot_name={
            HSRRoboCasaRobot.__name__: {"PickPlaceCounterToSink": accepted}
        }
    )

    assert (
        attempts.attempt(robot=HSRRoboCasaRobot(), task_name="PickPlaceCounterToSink")
        == accepted
    )


def test_a_task_without_a_recorded_attempt_raises():
    attempts = TaskAttempts(attempts_by_robot_name={HSRRoboCasaRobot.__name__: {}})

    with pytest.raises(MissingTaskAttemptError):
        attempts.attempt(robot=HSRRoboCasaRobot(), task_name="PickPlaceCounterToSink")
