"""
The runs the dashboard was asked for, performed one at a time, each in a process of its
own.
"""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum

from experiments.hsr_robocasa.run_task import TaskRunArgument
from experiments.hsr_robocasa.task_runs import (
    RunArchive,
    RunFile,
    RunFolder,
    RunOutcome,
)

# %% requests


@dataclass(kw_only=True)
class RunRequest:
    """
    A run of a task a viewer asked for.
    """

    robot_name: str
    """
    The name of the catalogue class of the robot that performs the task.
    """

    task_name: str
    """
    The name of the RoboCasa task.
    """

    seed: int = 0
    """
    The seed RoboCasa composes the task with.
    """

    floor_standing_height_factor: float | None = None
    """
    What the heights of the kitchen's floor-standing fixtures are multiplied by, or
    ``None`` for the robot's own factor.
    """


class QueueState(StrEnum):
    """
    Where a requested run is in the queue.
    """

    WAITING = "waiting"
    """
    The run waits for the runs before it to end.
    """

    RUNNING = "running"
    """
    The run's process is running.
    """

    ENDED = "ended"
    """
    The run's process has ended.
    """


@dataclass(kw_only=True)
class QueuedRun:
    """
    A requested run and where it is in the queue.
    """

    request: RunRequest
    """
    What was asked for.
    """

    folder: RunFolder
    """
    The folder the run is recorded in.
    """

    state: QueueState = QueueState.WAITING
    """
    Where the run is in the queue.
    """

    exit_code: int | None = None
    """
    The exit code of the run's process, or ``None`` while it has not ended.
    """


# %% the queue


@dataclass(kw_only=True)
class RunQueue:
    """
    Performs the requested runs one at a time, in the order they were asked for, each
    in a process of its own that records it in its folder of :attr:`archive`.
    """

    archive: RunArchive
    """
    The folder that holds one folder per run.
    """

    runs: list[QueuedRun] = field(default_factory=list)
    """
    Every run requested since the queue was made, in the order they were asked for.
    """

    waiting_runs: queue.Queue[QueuedRun] = field(default_factory=queue.Queue)
    """
    The runs not yet started.
    """

    def start(self) -> None:
        """
        Start performing the runs requested, now and later, in a thread of their own.
        """
        threading.Thread(target=self.work_through_runs, daemon=True).start()

    def submit(self, *, request: RunRequest) -> QueuedRun:
        """
        Ask for a run.

        :param request: The run asked for.
        :return: The run, waiting in the queue.
        """
        run = QueuedRun(
            request=request,
            folder=self.archive.new_folder(
                task_name=request.task_name, seed=request.seed
            ),
        )
        self.runs.append(run)
        self.waiting_runs.put(run)
        return run

    def queued_run(self, *, run_id: str) -> QueuedRun | None:
        """
        :param run_id: The name of a run.
        :return: The run of that name requested since the queue was made, or ``None``.
        """
        return next((run for run in self.runs if run.folder.run_id == run_id), None)

    def work_through_runs(self) -> None:
        """
        Perform the waiting runs one after the other, forever.
        """
        while True:
            self.perform(run=self.waiting_runs.get())

    def perform(self, *, run: QueuedRun) -> None:
        """
        Perform ``run`` in a process of its own, keep what it prints, and record it as
        crashed if the process ended before RoboCasa judged the task.

        :param run: The run to perform.
        """
        run.state = QueueState.RUNNING
        with (run.folder.directory / RunFile.LOG).open("w") as log:
            run.exit_code = subprocess.run(
                self.command(run=run), stdout=log, stderr=subprocess.STDOUT
            ).returncode
        run.state = QueueState.ENDED
        if not run.folder.has_record:
            return
        record = run.folder.load()
        if record.outcome != RunOutcome.RUNNING:
            return
        run.folder.save(
            record=replace(
                record,
                outcome=RunOutcome.CRASHED,
                duration=datetime.now() - record.started_at,
            )
        )

    def command(self, *, run: QueuedRun) -> list[str]:
        """
        :param run: The run to perform.
        :return: The command that performs it.
        """
        request = run.request
        height = (
            []
            if request.floor_standing_height_factor is None
            else [
                TaskRunArgument.FLOOR_STANDING_HEIGHT_FACTOR,
                str(request.floor_standing_height_factor),
            ]
        )
        return [
            sys.executable,
            "-m",
            "experiments.hsr_robocasa.run_task",
            request.task_name,
            TaskRunArgument.ROBOT,
            request.robot_name,
            TaskRunArgument.SEED,
            str(request.seed),
            TaskRunArgument.RUN_DIRECTORY,
            str(run.folder.directory),
            *height,
        ]
