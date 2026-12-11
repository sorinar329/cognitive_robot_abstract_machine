"""
The RoboCasa tasks each robot has a plan for, found among the modules of
:mod:`experiments.hsr_robocasa`.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from dataclasses import dataclass

from krrood.utils import recursive_subclasses
from typing_extensions import Self

import experiments.hsr_robocasa
from experiments.hsr_robocasa.exceptions import UnknownRunnableTaskError
from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask

# %% the registry


@dataclass(kw_only=True)
class RunnableTasks:
    """
    The RoboCasa tasks robots have a plan for, each a concrete task class named after
    the RoboCasa task it performs.
    """

    task_types: list[type[HSRRoboCasaTask]]
    """
    The task classes, sorted by task name.
    """

    @classmethod
    def from_package(cls) -> Self:
        """
        :return: The concrete task classes defined in the modules of
            :mod:`experiments.hsr_robocasa`, which are imported for it.
        """
        package = experiments.hsr_robocasa
        for module in pkgutil.iter_modules(package.__path__, f"{package.__name__}."):
            importlib.import_module(module.name)
        return cls(
            task_types=sorted(
                (
                    task_type
                    for task_type in recursive_subclasses(HSRRoboCasaTask)
                    if not inspect.isabstract(task_type)
                    and task_type.__module__.startswith(f"{package.__name__}.")
                ),
                key=lambda task_type: task_type.task_name,
            )
        )

    def task_names(self, *, robot_name: str) -> list[str]:
        """
        :param robot_name: The name of the robot's catalogue class.
        :return: The names of the RoboCasa tasks the robot has a plan for, sorted.
        """
        return [
            task_type.task_name
            for task_type in self.task_types
            if task_type.catalogue_robot.__name__ == robot_name
        ]

    def task_type(self, *, robot_name: str, task_name: str) -> type[HSRRoboCasaTask]:
        """
        :param robot_name: The name of the robot's catalogue class.
        :param task_name: The name of the RoboCasa task.
        :return: The class that performs the task with the robot.
        :raises UnknownRunnableTaskError: If the robot has no plan for the task.
        """
        for task_type in self.task_types:
            if (
                task_type.catalogue_robot.__name__ == robot_name
                and task_type.task_name == task_name
            ):
                return task_type
        raise UnknownRunnableTaskError(
            robot_name=robot_name,
            task_name=task_name,
            runnable_task_names=self.task_names(robot_name=robot_name),
        )
