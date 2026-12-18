"""
Exceptions raised while building the catalogue of RoboCasa365 kitchen tasks.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% labelling


@dataclass(kw_only=True)
class MissingCapabilityLabelError(DataclassException):
    """
    Raised when a RoboCasa task or subtask has no capabilities labelled for it.
    """

    task_or_subtask_name: str
    """
    The name of the task or subtask without a label.
    """

    def error_message(self) -> str:
        return f"No capabilities are labelled for the RoboCasa task or subtask {self.task_or_subtask_name!r}."

    def suggest_correction(self) -> str:
        return (
            f"Add {self.task_or_subtask_name!r} with the capabilities it requires to "
            "capability_labels.json."
        )


# %% attempts


@dataclass(kw_only=True)
class MissingTaskAttemptError(DataclassException):
    """
    Raised when the attempts of a robot record nothing for a task.
    """

    robot_name: str
    """
    The name of the robot's class.
    """

    task_name: str
    """
    The name of the task.
    """

    def error_message(self) -> str:
        return f"task_attempts.json records nothing for {self.robot_name} and {self.task_name!r}."

    def suggest_correction(self) -> str:
        return (
            f"Add {self.task_name!r} under {self.robot_name} in task_attempts.json, with "
            "the status not_tried_yet, or not_performable if the robot lacks a "
            "capability the task requires."
        )
