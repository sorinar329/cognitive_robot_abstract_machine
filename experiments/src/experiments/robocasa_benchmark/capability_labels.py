"""
The capabilities RoboCasa's tasks and subtasks require, as judged by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from typing_extensions import Self

from experiments.robocasa_benchmark.capabilities import Capability
from experiments.robocasa_benchmark.exceptions import MissingCapabilityLabelError
from experiments.robocasa_benchmark.kitchen_tasks import CatalogueFile

# %% labels


@dataclass(kw_only=True)
class CapabilityLabels:
    """
    The capabilities each RoboCasa task or subtask requires, judged from what it asks
    for and from the physical layout of RoboCasa's kitchens rather than by trying it.

    A label on a composite task adds to the labels of its subtasks; mobility is not
    labelled, since RoboCasa records it.
    """

    capabilities_by_name: dict[str, frozenset[Capability]]
    """
    The labelled capabilities, by the name of the task or subtask.
    """

    @classmethod
    def from_json(cls, *, data: dict[str, list[str]]) -> Self:
        """
        :param data: The content of :attr:`CatalogueFile.CAPABILITY_LABELS`.
        :return: The labels it holds.
        """
        return cls(
            capabilities_by_name={
                name: frozenset(Capability(value) for value in values)
                for name, values in data.items()
            }
        )

    @classmethod
    def load(cls) -> Self:
        """
        :return: The labels stored in :attr:`CatalogueFile.CAPABILITY_LABELS`.
        """
        return cls.from_json(
            data=json.loads(CatalogueFile.CAPABILITY_LABELS.read_text())
        )

    def labelled_capabilities(self, *, name: str) -> frozenset[Capability]:
        """
        :param name: The name of a RoboCasa task or subtask.
        :return: The capabilities labelled for it.
        :raises MissingCapabilityLabelError: If it has no label.
        """
        if name not in self.capabilities_by_name:
            raise MissingCapabilityLabelError(task_or_subtask_name=name)
        return self.capabilities_by_name[name]

    def required_capabilities(
        self, *, task_name: str, subtasks: tuple[str, ...]
    ) -> frozenset[Capability]:
        """
        :param task_name: The name of a RoboCasa task.
        :param subtasks: The names of its subtasks; empty for an atomic task and for a
            composite task RoboCasa names none for.
        :return: Everything labelled for the task's subtasks and for the task itself; a
            task without subtasks has to be labelled itself.
        """
        if not subtasks:
            return self.labelled_capabilities(name=task_name)
        return self.capabilities_by_name.get(task_name, frozenset()).union(
            *(self.labelled_capabilities(name=subtask) for subtask in subtasks)
        )
