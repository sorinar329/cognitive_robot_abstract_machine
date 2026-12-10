"""
The catalogue of RoboCasa365's kitchen tasks and what a robot needs for each of them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.adapters.json_serializer import from_json, to_json
from krrood.patterns.path_enumeration import PathEnumeration
from typing_extensions import TYPE_CHECKING, Self

from experiments.robocasa_benchmark.capabilities import Capability

if TYPE_CHECKING:
    from experiments.robocasa_benchmark.robots import RoboCasaRobot

# %% files


class CatalogueFile(PathEnumeration):
    """
    The data files the catalogue is made of.
    """

    KITCHEN_TASKS = Path(__file__).parent / "kitchen_tasks.json"
    """
    The catalogue itself, generated from RoboCasa by
    :mod:`experiments.robocasa_benchmark.catalogue_generation`.
    """

    CAPABILITY_LABELS = Path(__file__).parent / "capability_labels.json"
    """
    The capabilities each RoboCasa task or subtask requires, labelled by hand: a JSON
    object from its name to the values of :class:`Capability` members.
    """

    TASK_ATTEMPTS = Path(__file__).parent / "task_attempts.json"
    """
    Where each robot stands with each task, kept by hand: a JSON object from the name
    of a robot's class to an object from each task's name to its status and a note.
    """


# %% kitchen tasks


class TaskKind(StrEnum):
    """
    The two kinds of task RoboCasa365 defines.
    """

    ATOMIC = "atomic"
    """
    A task that exercises one skill, such as opening a drawer.
    """

    COMPOSITE = "composite"
    """
    A task made of several atomic tasks or similar subtasks in a row.
    """


class BenchmarkSplit(StrEnum):
    """
    The three groups RoboCasa365 divides its 50 target tasks into, under RoboCasa's own
    names for them.
    """

    ATOMIC_SEEN = "atomic_seen"
    """
    The 18 atomic target tasks.
    """

    COMPOSITE_SEEN = "composite_seen"
    """
    The 16 composite target tasks that also occur in RoboCasa's pretraining data.
    """

    COMPOSITE_UNSEEN = "composite_unseen"
    """
    The 16 composite target tasks that do not occur in RoboCasa's pretraining data.
    """


@dataclass(kw_only=True, frozen=True)
class KitchenTask:
    """
    One RoboCasa365 kitchen task and what a robot needs to perform it.
    """

    name: str
    """
    The name RoboCasa registers the task under, which is also the name of its class.
    """

    kind: TaskKind
    """
    Whether the task is atomic or composite.
    """

    subtasks: tuple[str, ...] = ()
    """
    The names of the subtasks RoboCasa labels a composite task with, in the order its
    labeler declares them; empty for an atomic task and where RoboCasa names none.
    """

    benchmark_split: BenchmarkSplit | None = None
    """
    The group of target tasks the task belongs to, or ``None`` if it is not a target
    task.
    """

    required_capabilities: tuple[Capability, ...] = ()
    """
    Everything a robot needs to perform the task, in the order :class:`Capability`
    declares them.
    """

    def is_performable_by(self, *, robot: RoboCasaRobot) -> bool:
        """
        :param robot: The robot to check.
        :return: Whether the robot has every capability the task requires.
        """
        return set(self.required_capabilities) <= robot.capabilities


@dataclass(kw_only=True)
class KitchenTaskCatalogue:
    """
    Every RoboCasa365 kitchen task, as stored in :attr:`CatalogueFile.KITCHEN_TASKS`.
    """

    tasks: list[KitchenTask]
    """
    The tasks, sorted by name.
    """

    @classmethod
    def load(cls) -> Self:
        """
        :return: The catalogue stored in :attr:`CatalogueFile.KITCHEN_TASKS`.
        """
        return from_json(json.loads(CatalogueFile.KITCHEN_TASKS.read_text()))

    def save(self) -> None:
        """
        Store the catalogue in :attr:`CatalogueFile.KITCHEN_TASKS`, replacing what is
        there.
        """
        CatalogueFile.KITCHEN_TASKS.write_text(
            json.dumps(to_json(self), indent=1) + "\n"
        )

    def tasks_performable_by(self, *, robot: RoboCasaRobot) -> list[KitchenTask]:
        """
        :param robot: The robot to select tasks for.
        :return: The tasks the robot has every required capability for.
        """
        return [task for task in self.tasks if task.is_performable_by(robot=robot)]
