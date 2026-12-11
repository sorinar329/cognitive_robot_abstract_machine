"""
Start the RoboCasa dashboard on this computer::

    python -m experiments.robocasa_dashboard
"""

from __future__ import annotations

import argparse
from enum import StrEnum
from pathlib import Path

import uvicorn

from experiments.hsr_robocasa.task_runs import RunArchive
from experiments.robocasa_dashboard.dashboard import Dashboard
from experiments.robocasa_dashboard.run_queue import RunQueue

# %% starting from the command line


class DashboardArgument(StrEnum):
    """
    The command line arguments of :func:`main`.
    """

    PORT = "--port"
    """
    The port the page is served on.
    """

    ARCHIVE_DIRECTORY = "--archive-directory"
    """
    The folder that holds one folder per run.
    """


def main() -> None:
    """
    Serve the dashboard on this computer until interrupted.
    """
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(DashboardArgument.PORT, type=int, default=8765)
    parser.add_argument(
        DashboardArgument.ARCHIVE_DIRECTORY, type=Path, default=RunArchive().directory
    )
    arguments = parser.parse_args()
    run_queue = RunQueue(archive=RunArchive(directory=arguments.archive_directory))
    run_queue.start()
    host = "127.0.0.1"
    print(f"RoboCasa dashboard: http://{host}:{arguments.port}")
    uvicorn.run(
        Dashboard(run_queue=run_queue).to_application(),
        host=host,
        port=arguments.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
