"""
What the dashboard shows and does: every robot's standing with every kitchen task, the
runs and their live view, and the web application that serves them.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from http import HTTPStatus
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from krrood.patterns.path_enumeration import PathEnumeration
from krrood.utils import recursive_subclasses
from typing_extensions import Iterator

from experiments.hsr_robocasa.exceptions import UnknownRunnableTaskError
from experiments.hsr_robocasa.simulation_view import OrbitCamera, ViewFile
from experiments.hsr_robocasa.task_registry import RunnableTasks
from experiments.hsr_robocasa.task_runs import RunFile, RunFolder, RunOutcome
from experiments.robocasa_benchmark.capabilities import Capability
from experiments.robocasa_benchmark.exceptions import MissingTaskAttemptError
from experiments.robocasa_benchmark.kitchen_tasks import (
    BenchmarkSplit,
    CatalogueFile,
    KitchenTaskCatalogue,
    TaskKind,
)
from experiments.robocasa_benchmark.robots import RoboCasaRobot
from experiments.robocasa_benchmark.task_attempts import (
    AttemptStatus,
    TaskAttempt,
    TaskAttempts,
)
from experiments.robocasa_dashboard.exceptions import (
    MissingRunFileError,
    RunNotWaitingError,
    UnknownRunError,
)
from experiments.robocasa_dashboard.run_queue import (
    QueueState,
    QueuedRun,
    RunQueue,
    RunRequest,
)

# %% files and addresses


class DashboardFile(PathEnumeration):
    """
    The files the dashboard serves as they are.
    """

    PAGE = Path(__file__).parent / "static" / "index.html"
    """
    The page, which asks the application for everything it shows.
    """


class Route(StrEnum):
    """
    The addresses the application answers.
    """

    PAGE = "/"
    """
    The page.
    """

    TASKS = "/api/tasks"
    """
    Every :class:`TaskRow`.
    """

    ATTEMPT = "/api/attempts/{robot_name}/{task_name}"
    """
    Where a robot stands with a task, which a viewer sets.
    """

    RUNS = "/api/runs"
    """
    Every :class:`RunSummary`, and where a viewer asks for a run.
    """

    RUN = "/api/runs/{run_id}"
    """
    A run, which a viewer may cancel while it waits.
    """

    RUN_LOG = "/api/runs/{run_id}/log"
    """
    What a run's process printed.
    """

    RUN_STREAM = "/api/runs/{run_id}/stream"
    """
    A run's live view, as :attr:`MediaType.FRAME_STREAM`.
    """

    RUN_VIDEO = "/api/runs/{run_id}/video"
    """
    A run's video.
    """

    RUN_CAMERA = "/api/runs/{run_id}/camera"
    """
    The camera a viewer asks a run to render from.
    """


class MediaType(StrEnum):
    """
    The media types of the application's answers that are not JSON.
    """

    TEXT = "text/plain"
    """
    A run's log.
    """

    VIDEO = "video/mp4"
    """
    A run's video.
    """

    FRAME_STREAM = "multipart/x-mixed-replace; boundary=frame"
    """
    A run's live view: a multipart response whose every part, separated by
    ``--frame``, replaces the one before.
    """


# %% what the page shows


@dataclass(kw_only=True)
class TaskRow:
    """
    Where a robot stands with a kitchen task, as a row of the page's table.
    """

    robot_name: str
    """
    The name of the robot's catalogue class.
    """

    task_name: str
    """
    The name of the RoboCasa task.
    """

    kind: TaskKind
    """
    Whether the task is atomic or composite.
    """

    benchmark_split: BenchmarkSplit | None
    """
    The part of the benchmark the task belongs to, if any.
    """

    required_capabilities: list[Capability]
    """
    What a robot needs to be able to do for the task.
    """

    attempt: TaskAttempt
    """
    Where the robot stands with the task.
    """

    is_runnable: bool
    """
    Whether the robot has a plan for the task that the dashboard can run.
    """


@dataclass(kw_only=True)
class RunSummary:
    """
    A run as the page lists it: requested and waiting, running, or ended.
    """

    run_id: str
    """
    The name of the run's folder.
    """

    request: RunRequest
    """
    The robot, task, seed and kitchen height of the run.
    """

    queue_state: QueueState
    """
    Where the run is in the queue; an earlier run of the archive counts as ended.
    """

    outcome: RunOutcome | None
    """
    How the run ended, or ``None`` while it has not started recording; crashed for a
    run whose process ended before it started recording.
    """

    started_at: datetime | None
    """
    When the task was started, or ``None`` while it has not started recording.
    """

    duration_seconds: float | None
    """
    How long the run took, or ``None`` while it has not ended.
    """

    has_video: bool
    """
    Whether the run has rendered a video.
    """

    runs_ahead: int | None = None
    """
    How many runs the queue performs before this one, or ``None`` if it does not wait.
    """

    exit_code: int | None = None
    """
    The exit code of the run's process, or ``None`` if this session did not start it or
    it has not ended.
    """


# %% the dashboard


@dataclass(kw_only=True)
class Dashboard:
    """
    Shows every robot's standing with every kitchen task, runs the tasks a robot has a
    plan for through :attr:`run_queue`, and records the standing a viewer sets.
    """

    catalogue: KitchenTaskCatalogue = field(default_factory=KitchenTaskCatalogue.load)
    """
    Every kitchen task.
    """

    runnable_tasks: RunnableTasks = field(default_factory=RunnableTasks.from_package)
    """
    The tasks a robot has a plan for.
    """

    run_queue: RunQueue
    """
    Performs the runs asked for, one at a time.
    """

    attempts_path: Path = CatalogueFile.TASK_ATTEMPTS
    """
    The file every robot's standing with every task is kept in.
    """

    frame_interval: float = 0.1
    """
    How often the live view looks for a new frame, in seconds.
    """

    attempts_lock: threading.Lock = field(default_factory=threading.Lock)
    """
    Keeps two viewers from writing :attr:`attempts_path` at once.
    """

    def task_rows(self) -> list[TaskRow]:
        """
        :return: A row per robot and kitchen task, robots in name order.
        """
        attempts = TaskAttempts.load(path=self.attempts_path)
        robots = sorted(
            (
                robot_type()
                for robot_type in recursive_subclasses(RoboCasaRobot)
                if robot_type.__name__ in attempts.attempts_by_robot_name
            ),
            key=lambda robot: type(robot).__name__,
        )
        return [
            TaskRow(
                robot_name=type(robot).__name__,
                task_name=task.name,
                kind=task.kind,
                benchmark_split=task.benchmark_split,
                required_capabilities=list(task.required_capabilities),
                attempt=attempts.attempt(robot=robot, task_name=task.name),
                is_runnable=task.name
                in self.runnable_tasks.task_names(robot_name=type(robot).__name__),
            )
            for robot in robots
            for task in self.catalogue.tasks
        ]

    def record_attempt(
        self, *, robot_name: str, task_name: str, attempt: TaskAttempt
    ) -> None:
        """
        Make ``attempt`` where the robot stands with the task, in
        :attr:`attempts_path`.

        :param robot_name: The name of the robot's catalogue class.
        :param task_name: The name of the task.
        :param attempt: Where the robot now stands with it.
        """
        with self.attempts_lock:
            attempts = TaskAttempts.load(path=self.attempts_path)
            attempts.record_attempt(
                robot_name=robot_name, task_name=task_name, attempt=attempt
            )
            attempts.save(path=self.attempts_path)

    def run_summaries(self) -> list[RunSummary]:
        """
        :return: The runs of this session not yet recording, newest first, then every
            run of the archive, newest first; each run once.
        """
        recorded_folders = self.run_queue.archive.folders()
        recorded_run_ids = {folder.run_id for folder in recorded_folders}
        not_recording = [
            run
            for run in reversed(self.run_queue.runs)
            if run.folder.run_id not in recorded_run_ids
            and run.state != QueueState.CANCELLED
        ]
        return [
            *(self.summary_of_queued_run(run=run) for run in not_recording),
            *(
                self.summary_of_recorded_run(folder=folder)
                for folder in recorded_folders
            ),
        ]

    def summary_of_queued_run(self, *, run: QueuedRun) -> RunSummary:
        """
        :param run: A run of this session that has not started recording.
        :return: Its summary.
        """
        return RunSummary(
            run_id=run.folder.run_id,
            request=run.request,
            queue_state=run.state,
            outcome=RunOutcome.CRASHED if run.state == QueueState.ENDED else None,
            started_at=None,
            duration_seconds=None,
            has_video=False,
            exit_code=run.exit_code,
            runs_ahead=(
                self.run_queue.runs_ahead(run=run)
                if run.state == QueueState.WAITING
                else None
            ),
        )

    def summary_of_recorded_run(self, *, folder: RunFolder) -> RunSummary:
        """
        :param folder: The folder of a run that has started recording.
        :return: Its summary.
        """
        record = folder.load()
        queued_run = self.run_queue.queued_run(run_id=folder.run_id)
        return RunSummary(
            run_id=folder.run_id,
            request=RunRequest(
                robot_name=record.robot_name,
                task_name=record.task_name,
                seed=record.seed,
                floor_standing_height_factor=record.floor_standing_height_factor,
            ),
            queue_state=QueueState.ENDED if queued_run is None else queued_run.state,
            outcome=record.outcome,
            started_at=record.started_at,
            duration_seconds=(
                None if record.duration is None else record.duration.total_seconds()
            ),
            has_video=(folder.directory / ViewFile.VIDEO).exists(),
            exit_code=None if queued_run is None else queued_run.exit_code,
        )

    def run_folder(self, *, run_id: str) -> RunFolder:
        """
        :param run_id: The name of a run.
        :return: The run's folder.
        :raises UnknownRunError: If no run of the archive has that name.
        """
        folder = self.run_queue.archive.folder(run_id=run_id)
        is_in_archive = (
            folder.directory.resolve().parent
            == self.run_queue.archive.directory.resolve()
        )
        if not is_in_archive or not folder.directory.is_dir():
            raise UnknownRunError(run_id=run_id)
        return folder

    def run_file(self, *, run_id: str, file_name: str) -> Path:
        """
        :param run_id: The name of a run.
        :param file_name: The name of one of the files it writes.
        :return: The path of that file.
        :raises MissingRunFileError: If the run has not written it yet.
        """
        path = self.run_folder(run_id=run_id).directory / file_name
        if not path.exists():
            raise MissingRunFileError(run_id=run_id, file_name=file_name)
        return path

    def is_live(self, *, run_id: str) -> bool:
        """
        :param run_id: The name of a run.
        :return: Whether the run waits or runs in this session's queue.
        """
        queued_run = self.run_queue.queued_run(run_id=run_id)
        return queued_run is not None and queued_run.state != QueueState.ENDED

    def frames(self, *, folder: RunFolder) -> Iterator[bytes]:
        """
        :param folder: The folder of a run.
        :return: The run's frames as the parts of :attr:`MediaType.FRAME_STREAM`, each new
            frame as it is rendered, until the run ends; an ended run's last frame alone.
        """
        frame_path = folder.directory / ViewFile.FRAME
        last_frame_time = None
        while True:
            is_live = self.is_live(run_id=folder.run_id)
            if frame_path.exists() and frame_path.stat().st_mtime_ns != last_frame_time:
                last_frame_time = frame_path.stat().st_mtime_ns
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + frame_path.read_bytes()
                    + b"\r\n"
                )
            if not is_live:
                return
            time.sleep(self.frame_interval)

    def to_application(self) -> FastAPI:
        """
        :return: The web application that serves the page and answers its requests.
        """
        application = FastAPI(title="RoboCasa dashboard")
        application.add_exception_handler(UnknownRunError, answer_not_found)
        application.add_exception_handler(MissingRunFileError, answer_not_found)
        application.add_exception_handler(MissingTaskAttemptError, answer_not_found)
        application.add_exception_handler(UnknownRunnableTaskError, answer_not_found)
        application.add_exception_handler(RunNotWaitingError, answer_conflict)

        @application.get(Route.PAGE)
        def page() -> FileResponse:
            return FileResponse(DashboardFile.PAGE)

        @application.get(Route.TASKS)
        def tasks() -> list[TaskRow]:
            return self.task_rows()

        @application.put(Route.ATTEMPT)
        def set_attempt(robot_name: str, task_name: str, attempt: TaskAttempt) -> None:
            self.record_attempt(
                robot_name=robot_name, task_name=task_name, attempt=attempt
            )

        @application.get(Route.RUNS)
        def runs() -> list[RunSummary]:
            return self.run_summaries()

        @application.delete(Route.RUN)
        def cancel(run_id: str) -> None:
            self.run_queue.cancel(run_id=run_id)

        @application.post(Route.RUNS)
        def submit(request: RunRequest) -> RunSummary:
            self.runnable_tasks.task_type(
                robot_name=request.robot_name, task_name=request.task_name
            )
            return self.summary_of_queued_run(
                run=self.run_queue.submit(request=request)
            )

        @application.get(Route.RUN_LOG)
        def log(run_id: str) -> FileResponse:
            return FileResponse(
                self.run_file(run_id=run_id, file_name=RunFile.LOG),
                media_type=MediaType.TEXT,
            )

        @application.get(Route.RUN_STREAM)
        def stream(run_id: str) -> StreamingResponse:
            return StreamingResponse(
                self.frames(folder=self.run_folder(run_id=run_id)),
                media_type=MediaType.FRAME_STREAM,
            )

        @application.get(Route.RUN_VIDEO)
        def video(run_id: str) -> FileResponse:
            return FileResponse(
                self.run_file(run_id=run_id, file_name=ViewFile.VIDEO),
                media_type=MediaType.VIDEO,
            )

        @application.put(Route.RUN_CAMERA)
        def set_camera(run_id: str, camera: OrbitCamera) -> None:
            camera.save(path=self.run_folder(run_id=run_id).directory / ViewFile.CAMERA)

        return application


def answer_not_found(request: Request, exception: Exception) -> JSONResponse:
    """
    Answer a request for a run, a file or a task that does not exist.

    :param request: The request.
    :param exception: Why it was not found.
    :return: A response with status 404 and the exception's message.
    """
    return JSONResponse(
        status_code=HTTPStatus.NOT_FOUND, content={"detail": str(exception)}
    )


def answer_conflict(request: Request, exception: Exception) -> JSONResponse:
    """
    Answer a request the state of a run does not allow, such as cancelling a run that
    has started.

    :param request: The request.
    :param exception: Why the run's state does not allow it.
    :return: A response with status 409 and the exception's message.
    """
    return JSONResponse(
        status_code=HTTPStatus.CONFLICT, content={"detail": str(exception)}
    )
