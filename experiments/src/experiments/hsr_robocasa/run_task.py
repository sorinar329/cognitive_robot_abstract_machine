"""
Run one of the HSR's RoboCasa tasks headless and record the run, from the command line::

    python -m experiments.hsr_robocasa.run_task OpenDrawer --seed 0
"""

from __future__ import annotations

import argparse
from enum import StrEnum
from pathlib import Path

from experiments.hsr_robocasa.task_registry import RunnableTasks
from experiments.hsr_robocasa.task_runs import RunArchive, RunFolder, TaskRun

# %% running from the command line


class TaskRunArgument(StrEnum):
    """
    The command line arguments of :func:`main`.
    """

    TASK_NAME = "task_name"
    """
    The name of the RoboCasa task to run.
    """

    ROBOT = "--robot"
    """
    The name of the catalogue class of the robot that performs it.
    """

    SEED = "--seed"
    """
    The seed RoboCasa composes the task with.
    """

    FLOOR_STANDING_HEIGHT_FACTOR = "--floor-standing-height-factor"
    """
    What the heights of the kitchen's floor-standing fixtures are multiplied by; the
    robot's own factor if left out.
    """

    RUN_DIRECTORY = "--run-directory"
    """
    An existing, empty folder to record the run in, instead of a new one in the archive.
    """

    ARCHIVE_DIRECTORY = "--archive-directory"
    """
    The folder that holds one folder per run.
    """


def main() -> None:
    """
    Run one task headless from the command line and print RoboCasa's verdict.
    """
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(TaskRunArgument.TASK_NAME)
    parser.add_argument(TaskRunArgument.ROBOT, default="HSRRoboCasaRobot")
    parser.add_argument(TaskRunArgument.SEED, type=int, default=0)
    parser.add_argument(TaskRunArgument.FLOOR_STANDING_HEIGHT_FACTOR, type=float)
    parser.add_argument(TaskRunArgument.RUN_DIRECTORY, type=Path)
    parser.add_argument(
        TaskRunArgument.ARCHIVE_DIRECTORY, type=Path, default=RunArchive().directory
    )
    arguments = parser.parse_args()
    task_type = RunnableTasks.from_package().task_type(
        robot_name=arguments.robot, task_name=arguments.task_name
    )
    folder = (
        RunFolder(directory=arguments.run_directory)
        if arguments.run_directory is not None
        else RunArchive(directory=arguments.archive_directory).new_folder(
            task_name=arguments.task_name, seed=arguments.seed
        )
    )
    record = TaskRun(
        task_type=task_type,
        seed=arguments.seed,
        floor_standing_height_factor=(
            task_type.catalogue_robot.floor_standing_height_factor
            if arguments.floor_standing_height_factor is None
            else arguments.floor_standing_height_factor
        ),
        folder=folder,
    ).perform()
    print(
        f"{record.task_name}, seed {record.seed}: {record.outcome} in "
        f"{record.duration}, recorded in {folder.directory}"
    )


if __name__ == "__main__":
    main()
