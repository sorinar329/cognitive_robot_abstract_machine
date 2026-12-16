"""
Tests of :class:`~experiments.hsr_robocasa.success_condition.RoboCasaSuccessCondition`:

RoboCasa's own success condition, judged on the world a task was loaded into.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
from typing_extensions import Any

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.adapters.robocasa_dataset.loader import (
    RoboCasaDatasetLoader,
    RoboCasaTask,
)
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.robocasa_task import TaskObject
from experiments.hsr_robocasa.success_condition import RoboCasaSuccessCondition

# %% a task placing into a sink


@dataclass(kw_only=True)
class ComposedTask:
    """
    A RoboCasa task loaded into a world, with the environment it was composed in.
    """

    environment: Any
    """
    The environment the task was composed in.
    """

    task: RoboCasaTask
    """
    The task, loaded from :attr:`environment`.
    """

    @property
    def placed_object(self) -> Body:
        """
        The object the task places.
        """
        [moved] = [
            body
            for body in self.task.manipulated_objects
            if body.name.name == TaskObject.OBJECT
        ]
        return moved

    def move_object_into_the_sink(self) -> None:
        """
        Move the placed object's centre to the centre of the sink's first interior, as
        RoboCasa declares it.
        """
        sink = self.environment.sink
        corner, *corners_along_axes = next(
            iter(sink.get_int_sites(relative=False).values())
        )
        centre = (
            np.asarray(corner)
            + sum(
                np.asarray(along) - np.asarray(corner) for along in corners_along_axes
            )
            / 2
        )
        world_T_object = self.placed_object.global_pose.to_np()
        world_T_object[:3, 3] = centre
        self.placed_object.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional(
                world_T_object, reference_frame=self.task.world.root
            )
        )

    def is_met(self, *, hand: Body) -> bool:
        """
        :return: Whether RoboCasa counts the task as done, with the robot's hand at
            ``hand``.
        """
        return RoboCasaSuccessCondition(environment=self.environment).is_met(
            world=self.task.world, hand=hand
        )


@pytest.fixture
def counter_to_sink() -> ComposedTask:
    """
    A PickPlaceCounterToSink scene, with its object still on the counter.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    loader = RoboCasaDatasetLoader()
    if not loader.directory.exists():
        pytest.skip("RoboCasa assets not downloaded.")
    environment = loader.build_task_environment(
        task_name="PickPlaceCounterToSink",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=1,
    )
    return ComposedTask(
        environment=environment,
        task=loader.load_task_from_environment(environment=environment),
    )


@pytest.fixture
def toaster_with_bread() -> ComposedTask:
    """
    A TurnOnToaster scene: a slice of bread in the toaster, its lever up.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    loader = RoboCasaDatasetLoader()
    if not loader.directory.exists():
        pytest.skip("RoboCasa assets not downloaded.")
    environment = loader.build_task_environment(
        task_name="TurnOnToaster",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=0,
    )
    return ComposedTask(
        environment=environment,
        task=loader.load_task_from_environment(environment=environment),
    )


def push_the_toaster_lever_down(toaster_with_bread: ComposedTask) -> None:
    """
    Slide every lever of the toaster to the end of its travel, in the world.
    """
    prefix = toaster_with_bread.environment.toaster.naming_prefix
    for connection in toaster_with_bread.task.world.connections:
        if connection.name.name.startswith(prefix) and "lever" in connection.name.name:
            connection.position = connection.dof.limits.upper.position


# %% the condition


def test_an_object_in_the_sink_with_the_hand_far_away_meets_the_condition(
    counter_to_sink,
):
    counter_to_sink.move_object_into_the_sink()

    assert counter_to_sink.is_met(hand=counter_to_sink.task.world.root)


def test_an_object_still_on_the_counter_does_not_meet_the_condition(counter_to_sink):
    assert not counter_to_sink.is_met(hand=counter_to_sink.task.world.root)


def test_an_object_in_the_sink_with_the_hand_at_it_does_not_meet_the_condition(
    counter_to_sink,
):
    counter_to_sink.move_object_into_the_sink()

    assert not counter_to_sink.is_met(hand=counter_to_sink.placed_object)


def test_a_toaster_lever_pushed_to_the_end_of_its_slide_meets_the_condition(
    toaster_with_bread,
):
    push_the_toaster_lever_down(toaster_with_bread)

    assert toaster_with_bread.is_met(hand=toaster_with_bread.task.world.root)


def test_a_toaster_lever_left_up_does_not_meet_the_condition(toaster_with_bread):
    assert not toaster_with_bread.is_met(hand=toaster_with_bread.task.world.root)
