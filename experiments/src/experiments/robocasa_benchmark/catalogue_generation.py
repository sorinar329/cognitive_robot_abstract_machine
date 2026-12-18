"""
Generates the catalogue of RoboCasa365's kitchen tasks from RoboCasa's own records and
the hand-written capability labels.

Which tasks exist, which of them are mobile and which belong to the target tasks comes
from RoboCasa's registry and documentation; the subtasks of a composite task from its
subtask labeler; everything else a task requires from
:attr:`~experiments.robocasa_benchmark.kitchen_tasks.CatalogueFile.CAPABILITY_LABELS`.

Regenerate the catalogue with::

    python -m experiments.robocasa_benchmark.catalogue_generation
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.patterns.classproperty import classproperty
from krrood.patterns.path_enumeration import PathEnumeration
from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)
from typing_extensions import Any, Self

from experiments.robocasa_benchmark.capabilities import Capability
from experiments.robocasa_benchmark.capability_labels import CapabilityLabels
from experiments.robocasa_benchmark.kitchen_tasks import (
    BenchmarkSplit,
    KitchenTask,
    KitchenTaskCatalogue,
    TaskKind,
)

with robocasa_version_assertions_relaxed():
    import robocasa
    import robocasa.utils.subtask_labeling
    from robocasa.environments.kitchen.kitchen import Kitchen
    from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, TARGET_TASKS
    from robocasa.utils.subtask_labeling.base import LABELERS
    from robosuite.environments.base import REGISTERED_ENVS

# %% RoboCasa's documentation


class TaskAttributeKey(StrEnum):
    """
    The keys of a task's entry in RoboCasa's task attribute files.
    """

    MOBILE = "mobile"
    """
    Whether the robot has to drive its base during the task.
    """


class MobileFlag(StrEnum):
    """
    The values RoboCasa writes under :attr:`TaskAttributeKey.MOBILE`.
    """

    YES = "Yes"
    """
    The robot has to drive its base.
    """


@dataclass(kw_only=True)
class RoboCasaTaskAttributes:
    """
    RoboCasa's own record of one task in its documentation.
    """

    mobile: bool
    """
    Whether the robot has to drive its base during the task.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, Any]) -> Self:
        """
        :param data: The task's entry in a task attribute file.
        :return: The attributes it records.
        """
        return cls(mobile=data[TaskAttributeKey.MOBILE] == MobileFlag.YES)


class RoboCasaDocumentationFile(PathEnumeration):
    """
    The files of RoboCasa's documentation that record its tasks' attributes, each a
    script that assigns one JSON object from task name to attributes.
    """

    ATOMIC_TASK_ATTRIBUTES = (
        Path(robocasa.__path__[0]).parent
        / "docs"
        / "atomic_tasks"
        / "atomic_task_attributes.js"
    )
    """
    The attributes of the atomic tasks.
    """

    COMPOSITE_TASK_ATTRIBUTES = (
        Path(robocasa.__path__[0]).parent
        / "docs"
        / "composite_tasks"
        / "composite_task_attributes.js"
    )
    """
    The attributes of the composite tasks.
    """

    def read_task_attributes(self) -> dict[str, RoboCasaTaskAttributes]:
        """
        :return: The attributes the file records, by task name.
        """
        script = self.read_text()
        data = json.loads(script[script.index("{") : script.rindex("}") + 1])
        return {
            name: RoboCasaTaskAttributes.from_json(data=entry)
            for name, entry in data.items()
        }


# %% generation


@dataclass(kw_only=True)
class KitchenTaskCatalogueGenerator:
    """
    Builds the catalogue of RoboCasa365's kitchen tasks from RoboCasa.
    """

    @classproperty
    def subtask_name_pattern(cls) -> re.Pattern[str]:
        """
        The form of a subtask name among the constants of a subtask labeler's module: one
        word of capitalised parts, such as ``PickPlaceCounterToSink`` or ``Tilt``.
        """
        return re.compile(r"[A-Z][a-z]+(?:[A-Z][a-zA-Z]*)*")

    def generate(self) -> KitchenTaskCatalogue:
        """
        :return: The catalogue of every task.
        """
        labels = CapabilityLabels.load()
        attributes = (
            RoboCasaDocumentationFile.COMPOSITE_TASK_ATTRIBUTES.read_task_attributes()
            | RoboCasaDocumentationFile.ATOMIC_TASK_ATTRIBUTES.read_task_attributes()
        )
        benchmark_splits = {
            name: BenchmarkSplit(split)
            for split, names in TARGET_TASKS.items()
            for name in names
        }
        tasks = []
        for name, kind in sorted(self.task_kinds.items()):
            subtasks = self.labelled_subtasks(task_name=name)
            capabilities = set(
                labels.required_capabilities(task_name=name, subtasks=subtasks)
            )
            if attributes[name].mobile:
                capabilities.add(Capability.MOBILITY)
            tasks.append(
                KitchenTask(
                    name=name,
                    kind=kind,
                    subtasks=subtasks,
                    benchmark_split=benchmark_splits.get(name),
                    required_capabilities=tuple(
                        capability
                        for capability in Capability
                        if capability in capabilities
                    ),
                )
            )
        return KitchenTaskCatalogue(tasks=tasks)

    @property
    def task_kinds(self) -> dict[str, TaskKind]:
        """
        The kind of every RoboCasa365 task, by name: the atomic tasks of RoboCasa's
        dataset registry and the composite tasks RoboCasa registers.
        """
        composite_task_names = [
            name
            for name, task_class in REGISTERED_ENVS.items()
            if issubclass(task_class, Kitchen)
            and ".composite." in task_class.__module__
        ]
        return {name: TaskKind.ATOMIC for name in ATOMIC_TASK_DATASETS} | {
            name: TaskKind.COMPOSITE for name in composite_task_names
        }

    def labelled_subtasks(self, *, task_name: str) -> tuple[str, ...]:
        """
        :param task_name: The name of a task.
        :return: The subtask names among the public constants of the module of the
            task's subtask labeler, in the order the module defines them; empty for a
            task without a labeler.
        """
        if task_name not in LABELERS:
            return ()
        module = sys.modules[LABELERS[task_name].__module__]
        return tuple(
            dict.fromkeys(
                value
                for constant, value in vars(module).items()
                if not constant.startswith("_")
                and isinstance(value, str)
                and self.subtask_name_pattern.fullmatch(value)
            )
        )


if __name__ == "__main__":
    KitchenTaskCatalogueGenerator().generate().save()
