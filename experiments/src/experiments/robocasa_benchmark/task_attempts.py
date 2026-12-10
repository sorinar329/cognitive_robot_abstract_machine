"""
Where each robot stands with each RoboCasa365 kitchen task: out of its reach, not tried
yet, failed, or accepted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Self

from experiments.robocasa_benchmark.exceptions import MissingTaskAttemptError
from experiments.robocasa_benchmark.kitchen_tasks import CatalogueFile
from experiments.robocasa_benchmark.robots import RoboCasaRobot

# %% the status of a task


class AttemptStatus(StrEnum):
    """
    How far a robot has got with a kitchen task.
    """

    NOT_PERFORMABLE = "not_performable"
    """
    The robot lacks a capability the task requires, so the task is not tried.
    """

    NOT_TRIED_YET = "not_tried_yet"
    """
    The robot has every capability the task requires, but nobody has run it yet.
    """

    IN_PROGRESS = "in_progress"
    """
    A plan for the task is being written or tuned.
    """

    FAILED = "failed"
    """
    The task was run, and RoboCasa's success check did not pass.
    """

    CLAUDE_ACCEPTED = "claude_accepted"
    """
    Claude ran the task and RoboCasa's success check passed; no person has watched it
    yet.
    """

    HUMAN_ACCEPTED = "human_accepted"
    """
    A person watched the robot perform the task and accepted it.
    """


class TaskAttemptKey(StrEnum):
    """
    The keys of a task's entry in :attr:`CatalogueFile.TASK_ATTEMPTS`.
    """

    STATUS = "status"
    """
    The value of the task's :class:`AttemptStatus`.
    """

    NOTE = "note"
    """
    What was tried and what came of it.
    """

    CODE_REVIEWED_BY_HUMAN = "code_reviewed_by_human"
    """
    Whether a person has reviewed the code of the task's plan.
    """


# %% attempts


@dataclass(kw_only=True, frozen=True)
class TaskAttempt:
    """
    Where one robot stands with one kitchen task.
    """

    status: AttemptStatus
    """
    How far the robot has got with the task.
    """

    note: str = ""
    """
    What was tried and what came of it, such as the seeds that passed; empty if
    nothing is noted.
    """

    code_reviewed_by_human: bool = False
    """
    Whether a person has reviewed the code of the task's plan, apart from watching it
    run.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, str | bool]) -> Self:
        """
        :param data: A task's entry in :attr:`CatalogueFile.TASK_ATTEMPTS`.
        :return: The attempt the entry records.
        """
        return cls(
            status=AttemptStatus(data[TaskAttemptKey.STATUS]),
            note=data.get(TaskAttemptKey.NOTE, ""),
            code_reviewed_by_human=data[TaskAttemptKey.CODE_REVIEWED_BY_HUMAN],
        )


@dataclass(kw_only=True)
class TaskAttempts:
    """
    Where each robot stands with each kitchen task, as kept by hand in
    :attr:`CatalogueFile.TASK_ATTEMPTS`.
    """

    attempts_by_robot_name: dict[str, dict[str, TaskAttempt]]
    """
    The attempts, by the name of the robot's class and then by the task's name.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, dict[str, dict[str, str | bool]]]) -> Self:
        """
        :param data: The content of :attr:`CatalogueFile.TASK_ATTEMPTS`.
        :return: The attempts it records.
        """
        return cls(
            attempts_by_robot_name={
                robot_name: {
                    task_name: TaskAttempt.from_json(data=entry)
                    for task_name, entry in entries.items()
                }
                for robot_name, entries in data.items()
            }
        )

    @classmethod
    def load(cls) -> Self:
        """
        :return: The attempts recorded in :attr:`CatalogueFile.TASK_ATTEMPTS`.
        """
        return cls.from_json(data=json.loads(CatalogueFile.TASK_ATTEMPTS.read_text()))

    def attempt(self, *, robot: RoboCasaRobot, task_name: str) -> TaskAttempt:
        """
        :param robot: The robot the task is performed by.
        :param task_name: The name of the task.
        :return: Where the robot stands with the task.
        :raises MissingTaskAttemptError: If nothing is recorded for them.
        """
        robot_name = type(robot).__name__
        attempts = self.attempts_by_robot_name.get(robot_name, {})
        if task_name not in attempts:
            raise MissingTaskAttemptError(robot_name=robot_name, task_name=task_name)
        return attempts[task_name]

    def task_names_with_status(
        self, *, robot: RoboCasaRobot, status: AttemptStatus
    ) -> list[str]:
        """
        :param robot: The robot the tasks are performed by.
        :param status: The status to select.
        :return: The names of the tasks the robot stands at ``status`` with, sorted.
        """
        return sorted(
            task_name
            for task_name, attempt in self.attempts_by_robot_name.get(
                type(robot).__name__, {}
            ).items()
            if attempt.status == status
        )
