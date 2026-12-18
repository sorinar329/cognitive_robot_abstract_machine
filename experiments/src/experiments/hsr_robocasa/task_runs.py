"""
Runs of the HSR's RoboCasa tasks, headless, each recorded in a folder of its own outside
the repository: which task, seed and kitchen, from which commit, and RoboCasa's verdict.
"""

from __future__ import annotations

import logging

import json
import subprocess
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum, StrEnum
from pathlib import Path

from krrood.adapters.json_serializer import from_json, to_json
from typing_extensions import Self

from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask
from experiments.hsr_robocasa.simulation_view import SimulationView

# %% where a run comes from


class GitQuery(Enum):
    """
    The git commands that tell which version of the repository a run used.
    """

    CURRENT_COMMIT = ("git", "rev-parse", "HEAD")
    """
    Prints the commit checked out.
    """

    TRACKED_CHANGES = ("git", "status", "--porcelain", "--untracked-files=no")
    """
    Prints one line per tracked file changed since that commit.
    """

    def answer(self, *, directory: Path) -> str:
        """
        :param directory: A directory inside the checkout.
        :return: What the command prints there, without surrounding whitespace.
        """
        return subprocess.run(
            self.value, cwd=directory, capture_output=True, text=True, check=True
        ).stdout.strip()


@dataclass(kw_only=True, frozen=True)
class SourceVersion:
    """
    The version of the repository a run used.
    """

    commit: str
    """
    The commit that was checked out.
    """

    has_uncommitted_changes: bool
    """
    Whether tracked files differed from :attr:`commit`, so the commit alone does not
    reproduce the run.
    """

    @classmethod
    def from_checkout(cls, *, directory: Path) -> Self:
        """
        :param directory: A directory inside the checkout.
        :return: The version checked out there.
        """
        return cls(
            commit=GitQuery.CURRENT_COMMIT.answer(directory=directory),
            has_uncommitted_changes=bool(
                GitQuery.TRACKED_CHANGES.answer(directory=directory)
            ),
        )


# %% the record of a run


class RunOutcome(StrEnum):
    """
    How a run of a task ended, or that it has not ended yet.
    """

    RUNNING = "running"
    """
    The run has started and has not ended yet.
    """

    SUCCEEDED = "succeeded"
    """
    The run ended and RoboCasa's success check passed.
    """

    FAILED = "failed"
    """
    The run ended and RoboCasa's success check did not pass.
    """

    CRASHED = "crashed"
    """
    The run's process ended before RoboCasa judged the task, as found by whoever started
    the process.
    """


@dataclass(kw_only=True)
class RunRecord:
    """
    What a run of a task was and how it ended.
    """

    robot_name: str
    """
    The name of the catalogue class of the robot that performed the task.
    """

    task_name: str
    """
    The name of the RoboCasa task.
    """

    seed: int
    """
    The seed RoboCasa composed the task with.
    """

    floor_standing_height_factor: float
    """
    What the heights of the kitchen's floor-standing fixtures were multiplied by.
    """

    started_at: datetime
    """
    When the run started.
    """

    source_version: SourceVersion
    """
    The version of the repository the run used.
    """

    outcome: RunOutcome = RunOutcome.RUNNING
    """
    How the run ended.
    """

    duration: timedelta | None = None
    """
    How long the run took, or ``None`` while it has not ended.
    """


class RunFile(StrEnum):
    """
    The files in a run's folder.
    """

    RECORD = "record.json"
    """
    The run's :class:`RunRecord`.
    """

    LOG = "log.txt"
    """
    What the run's process printed, kept by whoever started the process.
    """


@dataclass(kw_only=True)
class RunFolder:
    """
    The folder one run keeps its files in, named after the run.
    """

    directory: Path
    """
    The folder.
    """

    @property
    def run_id(self) -> str:
        """
        The name the run is told apart by: the folder's name.
        """
        return self.directory.name

    def save(self, *, record: RunRecord) -> None:
        """
        Store ``record`` as the run's record, so that a reader never sees it half
        written.

        :param record: The record to store.
        """
        draft = self.directory / f".{RunFile.RECORD}"
        draft.write_text(json.dumps(to_json(record), indent=1) + "\n")
        draft.replace(self.directory / RunFile.RECORD)

    def load(self) -> RunRecord:
        """
        :return: The run's record.
        """
        return from_json(json.loads((self.directory / RunFile.RECORD).read_text()))

    @property
    def has_record(self) -> bool:
        """
        Whether the run has stored a record yet.
        """
        return (self.directory / RunFile.RECORD).exists()


@dataclass(kw_only=True)
class RunArchive:
    """
    The folder that holds one folder per run.
    """

    directory: Path = field(
        default_factory=lambda: Path.home() / ".local/share/cram/robocasa_runs"
    )
    """
    The folder.
    """

    def new_folder(self, *, task_name: str, seed: int) -> RunFolder:
        """
        :param task_name: The name of the RoboCasa task the run performs.
        :param seed: The seed the run composes the task with.
        :return: A new, empty folder for a run starting now.
        """
        directory = (
            self.directory
            / f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}_{task_name}_seed-{seed}"
        )
        directory.mkdir(parents=True)
        return RunFolder(directory=directory)

    def folders(self) -> list[RunFolder]:
        """
        :return: The folders of the runs that stored a record, the newest first.
        """
        if not self.directory.exists():
            return []
        folders = [
            RunFolder(directory=directory)
            for directory in self.directory.iterdir()
            if directory.is_dir()
        ]
        return sorted(
            (folder for folder in folders if folder.has_record),
            key=lambda folder: folder.run_id,
            reverse=True,
        )

    def folder(self, *, run_id: str) -> RunFolder:
        """
        :param run_id: The name of the run.
        :return: The run's folder.
        """
        return RunFolder(directory=self.directory / run_id)


# %% performing a run


@dataclass(kw_only=True)
class TaskRun:
    """
    One headless run of a task, recorded in its folder as it starts and as it ends.
    """

    task_type: type[HSRRoboCasaTask]
    """
    The class that performs the task.
    """

    seed: int
    """
    The seed RoboCasa composes the task with.
    """

    floor_standing_height_factor: float
    """
    What the heights of the kitchen's floor-standing fixtures are multiplied by.
    """

    folder: RunFolder
    """
    The folder the run is recorded in.
    """

    is_viewed: bool = True
    """
    Whether the running simulation is rendered into :attr:`folder`: its latest frame
    and its video.
    """

    def perform(self) -> RunRecord:
        """
        Perform the task and record RoboCasa's verdict on it, on the world the plan
        left also if the plan failed.

        :return: The run's final record.
        """
        record = RunRecord(
            robot_name=self.task_type.catalogue_robot.__name__,
            task_name=self.task_type.task_name,
            seed=self.seed,
            floor_standing_height_factor=self.floor_standing_height_factor,
            started_at=datetime.now(),
            source_version=SourceVersion.from_checkout(directory=Path(__file__).parent),
        )
        self.folder.save(record=record)
        task = self.task_type(
            seed=self.seed,
            headless=True,
            floor_standing_height_factor=self.floor_standing_height_factor,
            simulation_view=(
                SimulationView(directory=self.folder.directory)
                if self.is_viewed
                else None
            ),
        )
        outcome = task.attempt()
        if not outcome.plan_outcome.succeeded:
            logging.getLogger(__name__).warning(
                "The plan of %s, seed %s, failed: %s",
                record.task_name,
                record.seed,
                outcome.plan_outcome.failure,
            )
        succeeded = task.is_successful(world=outcome.world)
        record = replace(
            record,
            outcome=RunOutcome.SUCCEEDED if succeeded else RunOutcome.FAILED,
            duration=datetime.now() - record.started_at,
        )
        self.folder.save(record=record)
        return record
