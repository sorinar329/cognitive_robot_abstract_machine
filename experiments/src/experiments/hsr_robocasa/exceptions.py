"""
Exceptions raised while running the HSR's RoboCasa tasks.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% runnable tasks


@dataclass(kw_only=True)
class UnknownRunnableTaskError(DataclassException):
    """
    Raised when a robot has no plan for the RoboCasa task asked for.
    """

    robot_name: str
    """
    The name of the robot's catalogue class.
    """

    task_name: str
    """
    The name of the RoboCasa task asked for.
    """

    runnable_task_names: list[str]
    """
    The names of the tasks the robot has a plan for.
    """

    def error_message(self) -> str:
        return (
            f"{self.robot_name} has no plan for the RoboCasa task {self.task_name!r}."
        )

    def suggest_correction(self) -> str:
        return (
            f"Pick one of {', '.join(self.runnable_task_names) or 'no tasks yet'}, or "
            f"add a subclass named {self.task_name} to experiments.hsr_robocasa."
        )
