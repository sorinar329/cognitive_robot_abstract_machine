"""
The runs the dashboard was asked for, performed one at a time, each in a process of its
own.
"""

from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum

from experiments.hsr_robocasa.run_task import TaskRunArgument
from experiments.robocasa_dashboard.exceptions import (
    RunNotWaitingError,
    UnknownRunError,
)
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

    CANCELLED = "cancelled"
    """
    A viewer cancelled the run before it started.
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

    state_lock: threading.Lock = field(default_factory=threading.Lock)
    """
    Keeps a run from being cancelled while it is being started.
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

    def runs_ahead(self, *, run: QueuedRun) -> int:
        """
        :param run: A run of this queue.
        :return: How many runs asked for before ``run`` still wait or run.
        """
        earlier_runs = self.runs[: self.runs.index(run)]
        return sum(
            1
            for earlier_run in earlier_runs
            if earlier_run.state in (QueueState.WAITING, QueueState.RUNNING)
        )

    def cancel(self, *, run_id: str) -> None:
        """
        Take a waiting run out of the queue and remove its folder.

        :param run_id: The name of the run.
        :raises UnknownRunError: If this queue has no run of that name.
        :raises RunNotWaitingError: If the run no longer waits.
        """
        run = self.queued_run(run_id=run_id)
        if run is None:
            raise UnknownRunError(run_id=run_id)
        with self.state_lock:
            if run.state != QueueState.WAITING:
                raise RunNotWaitingError(run_id=run_id, state=run.state)
            run.state = QueueState.CANCELLED
        shutil.rmtree(run.folder.directory)

    def work_through_runs(self) -> None:
        """
        Perform the waiting runs one after the other, forever.
        """
        while True:
            self.perform_next()

    def perform_next(self) -> None:
        """
        Wait for the next run asked for and perform it, unless it was cancelled.
        """
        run = self.waiting_runs.get()
        with self.state_lock:
            if run.state == QueueState.CANCELLED:
                return
            run.state = QueueState.RUNNING
        self.perform(run=run)

    def perform(self, *, run: QueuedRun) -> None:
        """
        Perform ``run`` in a process of its own, keep what it prints, and record it as
        crashed if the process ended before RoboCasa judged the task.

        :param run: The run to perform, already marked as running.
        """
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
