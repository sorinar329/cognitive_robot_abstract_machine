"""
Exceptions raised by the RoboCasa dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.exceptions import DataclassException

# %% runs


@dataclass(kw_only=True)
class UnknownRunError(DataclassException):
    """
    Raised when no run of the archive has the name asked for.
    """

    run_id: str
    """
    The name asked for.
    """

    def error_message(self) -> str:
        return f"No run is named {self.run_id!r}."

    def suggest_correction(self) -> str:
        return "Pick a run from the list of runs."


@dataclass(kw_only=True)
class MissingRunFileError(DataclassException):
    """
    Raised when a run has not written the file asked for, such as a video before its
    first frame.
    """

    run_id: str
    """
    The name of the run.
    """

    file_name: str
    """
    The name of the missing file.
    """

    def error_message(self) -> str:
        return f"The run {self.run_id!r} has no {self.file_name} yet."

    def suggest_correction(self) -> str:
        return "Wait until the run has rendered its first frame."


@dataclass(kw_only=True)
class RunNotWaitingError(DataclassException):
    """
    Raised when a run that has already started, ended or been cancelled is to be
    cancelled.
    """

    run_id: str
    """
    The name of the run.
    """

    state: str
    """
    Where the run is in the queue.
    """

    def error_message(self) -> str:
        return f"The run {self.run_id!r} is {self.state}, so it cannot be cancelled."

    def suggest_correction(self) -> str:
        return "Cancel only a run that still waits in the queue."
