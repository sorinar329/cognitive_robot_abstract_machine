"""
Tests of :mod:`experiments.robocasa_dashboard`: the task table, setting where a robot
stands with a task, asking for runs, the queue that performs them and a run's files.
"""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass, replace
from datetime import datetime
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from experiments.hsr_robocasa.simulation_view import OrbitCamera, ViewFile
from experiments.hsr_robocasa.task_runs import (
    RunArchive,
    RunFile,
    RunOutcome,
    RunRecord,
    SourceVersion,
)
from experiments.robocasa_benchmark.kitchen_tasks import (
    CatalogueFile,
    KitchenTaskCatalogue,
)
from experiments.robocasa_benchmark.robots import HSRRoboCasaRobot
from experiments.robocasa_benchmark.task_attempts import (
    AttemptStatus,
    TaskAttempt,
    TaskAttempts,
)
from experiments.robocasa_dashboard.dashboard import Dashboard, MediaType, Route
from experiments.robocasa_dashboard.exceptions import UnknownRunError
from experiments.robocasa_dashboard.run_queue import (
    QueueState,
    QueuedRun,
    RunQueue,
    RunRequest,
)

# %% fixtures


@pytest.fixture
def attempts_path(tmp_path: Path) -> Path:
    """
    A copy of the task attempts file, for the dashboard to write.
    """
    path = tmp_path / "task_attempts.json"
    shutil.copy(CatalogueFile.TASK_ATTEMPTS, path)
    return path


@pytest.fixture
def dashboard(tmp_path: Path, attempts_path: Path) -> Dashboard:
    """
    A dashboard whose queue never starts a run, over an empty archive.
    """
    return Dashboard(
        run_queue=RunQueue(archive=RunArchive(directory=tmp_path / "runs")),
        attempts_path=attempts_path,
        frame_interval=0.01,
    )


@pytest.fixture
def client(dashboard: Dashboard) -> TestClient:
    """
    A client of the dashboard's web application.
    """
    return TestClient(dashboard.to_application())


def record_of(*, request: RunRequest) -> RunRecord:
    """
    :param request: A run asked for.
    :return: The record the run's process writes when it starts the task.
    """
    return RunRecord(
        robot_name=request.robot_name,
        task_name=request.task_name,
        seed=request.seed,
        floor_standing_height_factor=0.9,
        started_at=datetime.now(),
        source_version=SourceVersion(commit="0" * 40, has_uncommitted_changes=False),
    )


open_drawer = RunRequest(robot_name="HSRRoboCasaRobot", task_name="OpenDrawer", seed=1)

# %% the task table


def test_the_table_has_a_row_per_kitchen_task_for_the_hsr(client: TestClient) -> None:
    rows = client.get(Route.TASKS).json()

    assert sorted(row["task_name"] for row in rows) == sorted(
        task.name for task in KitchenTaskCatalogue.load().tasks
    )


def test_a_row_shows_the_recorded_attempt_and_whether_the_task_is_runnable(
    client: TestClient,
) -> None:
    rows = client.get(Route.TASKS).json()

    [row] = [row for row in rows if row["task_name"] == "OpenDrawer"]
    expected = TaskAttempts.load().attempt(
        robot=HSRRoboCasaRobot(), task_name="OpenDrawer"
    )
    assert TaskAttempt(**row["attempt"]) == expected
    assert row["is_runnable"]


# %% setting where a robot stands


def test_setting_an_attempt_writes_it_to_the_attempts_file(
    client: TestClient, attempts_path: Path
) -> None:
    attempt = TaskAttempt(
        status=AttemptStatus.FAILED, note="slipped off", code_reviewed_by_human=True
    )

    response = client.put(
        Route.ATTEMPT.format(robot_name="HSRRoboCasaRobot", task_name="CloseDrawer"),
        json={
            "status": attempt.status,
            "note": attempt.note,
            "code_reviewed_by_human": attempt.code_reviewed_by_human,
        },
    )

    assert response.status_code == 200
    stored = TaskAttempts.load(path=attempts_path)
    assert stored.attempt(robot=HSRRoboCasaRobot(), task_name="CloseDrawer") == attempt


def test_setting_an_attempt_for_a_task_not_in_the_catalogue_is_not_found(
    client: TestClient,
) -> None:
    response = client.put(
        Route.ATTEMPT.format(robot_name="HSRRoboCasaRobot", task_name="Juggle"),
        json={"status": AttemptStatus.FAILED},
    )

    assert response.status_code == 404


# %% asking for runs


def test_a_run_asked_for_waits_in_the_queue_and_is_listed(client: TestClient) -> None:
    submitted = client.post(Route.RUNS, json=open_drawer.__dict__).json()

    [listed] = client.get(Route.RUNS).json()
    assert listed == submitted
    assert listed["queue_state"] == QueueState.WAITING
    assert RunRequest(**listed["request"]) == open_drawer


def test_a_recording_run_is_listed_with_its_outcome(
    client: TestClient, dashboard: Dashboard
) -> None:
    run = dashboard.run_queue.submit(request=open_drawer)
    run.folder.save(
        record=replace(record_of(request=open_drawer), outcome=RunOutcome.SUCCEEDED)
    )

    [listed] = client.get(Route.RUNS).json()

    assert listed["run_id"] == run.folder.run_id
    assert listed["outcome"] == RunOutcome.SUCCEEDED


def test_a_run_nobody_asked_for_is_not_found(client: TestClient) -> None:
    assert client.get(Route.RUN_LOG.format(run_id="nothing")).status_code == 404


def test_a_run_of_a_task_without_a_plan_is_not_found_and_not_queued(
    client: TestClient, dashboard: Dashboard
) -> None:
    request = replace(open_drawer, task_name="Juggle")

    response = client.post(Route.RUNS, json=request.__dict__)

    assert response.status_code == HTTPStatus.NOT_FOUND
    assert dashboard.run_queue.runs == []


def test_the_folder_holding_the_archive_is_not_a_run(dashboard: Dashboard) -> None:
    dashboard.run_queue.archive.directory.mkdir()

    with pytest.raises(UnknownRunError):
        dashboard.run_folder(run_id="..")


# %% the queue


@dataclass(kw_only=True)
class QueueWhoseRunsCrash(RunQueue):
    """
    A queue whose every run's process ends with an error, without a verdict.
    """

    def command(self, *, run: QueuedRun) -> list[str]:
        return [sys.executable, "-c", "print('starting'); raise SystemExit(3)"]


def test_a_run_whose_process_ends_without_a_verdict_is_recorded_as_crashed(
    tmp_path: Path,
) -> None:
    queue = QueueWhoseRunsCrash(archive=RunArchive(directory=tmp_path))
    run = queue.submit(request=open_drawer)
    run.folder.save(record=record_of(request=open_drawer))

    queue.perform(run=run)

    assert run.state == QueueState.ENDED
    assert run.exit_code == 3
    assert run.folder.load().outcome == RunOutcome.CRASHED
    assert (run.folder.directory / RunFile.LOG).read_text() == "starting\n"


def test_a_run_whose_process_ends_before_recording_is_listed_as_crashed(
    tmp_path,
) -> None:
    queue = QueueWhoseRunsCrash(archive=RunArchive(directory=tmp_path))
    run = queue.submit(request=open_drawer)
    queue.perform(run=run)

    [listed] = Dashboard(run_queue=queue).run_summaries()

    assert listed.outcome == RunOutcome.CRASHED
    assert listed.exit_code == run.exit_code


def test_a_waiting_run_is_listed_with_the_runs_ahead_of_it(client) -> None:
    client.post(Route.RUNS, json=open_drawer.__dict__)
    client.post(Route.RUNS, json=open_drawer.__dict__)

    later, earlier = client.get(Route.RUNS).json()

    assert (earlier["runs_ahead"], later["runs_ahead"]) == (0, 1)


def test_a_cancelled_run_is_neither_listed_nor_performed(tmp_path) -> None:
    queue = QueueWhoseRunsCrash(archive=RunArchive(directory=tmp_path))
    run = queue.submit(request=open_drawer)
    client = TestClient(Dashboard(run_queue=queue).to_application())

    response = client.delete(Route.RUN.format(run_id=run.folder.run_id))
    queue.perform_next()

    assert response.status_code == HTTPStatus.OK
    assert client.get(Route.RUNS).json() == []
    assert not run.folder.directory.exists()
    assert run.exit_code is None


def test_a_run_that_has_started_cannot_be_cancelled(client, dashboard) -> None:
    run = dashboard.run_queue.submit(request=open_drawer)
    run.state = QueueState.RUNNING

    response = client.delete(Route.RUN.format(run_id=run.folder.run_id))

    assert response.status_code == HTTPStatus.CONFLICT
    assert run.state == QueueState.RUNNING


# %% a run's files


def test_an_ended_run_streams_its_last_frame_once(
    client: TestClient, dashboard: Dashboard
) -> None:
    run = dashboard.run_queue.submit(request=open_drawer)
    run.state = QueueState.ENDED
    frame = b"\xff\xd8 a jpeg \xff\xd9"
    (run.folder.directory / ViewFile.FRAME).write_bytes(frame)

    response = client.get(Route.RUN_STREAM.format(run_id=run.folder.run_id))

    assert response.headers["content-type"] == MediaType.FRAME_STREAM
    assert response.content.count(frame) == 1


def test_the_live_view_of_a_run_nobody_asked_for_is_not_found(
    client: TestClient,
) -> None:
    response = client.get(Route.RUN_STREAM.format(run_id="nothing"))

    assert response.status_code == HTTPStatus.NOT_FOUND


def test_the_camera_a_viewer_asks_for_is_stored_for_the_run(
    client: TestClient, dashboard: Dashboard
) -> None:
    run = dashboard.run_queue.submit(request=open_drawer)
    camera = OrbitCamera(azimuth=30.0, elevation=-50.0, distance=3.0)

    client.put(Route.RUN_CAMERA.format(run_id=run.folder.run_id), json=camera.__dict__)

    assert OrbitCamera.load(path=run.folder.directory / ViewFile.CAMERA) == camera
