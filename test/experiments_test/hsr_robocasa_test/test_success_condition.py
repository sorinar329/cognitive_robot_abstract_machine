"""
Tests of :class:`~experiments.hsr_robocasa.success_condition.RoboCasaSuccessCondition`:

RoboCasa's own success condition, judged on the world a task was loaded into, over the
steps of a run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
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
from experiments.hsr_robocasa.success_condition import (
    HandTouch,
    RoboCasaRobotBody,
    RoboCasaStep,
    RoboCasaStepReading,
    RoboCasaSuccessCondition,
)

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

    def set_placed_object_above_the_container(self, *, gap: float) -> None:
        """
        Set the placed object over the origin of the container RoboCasa adds, the
        nearest of its geoms ``gap`` above the container's in RoboCasa's environment.
        """
        container = self.task.world.get_body_by_name(name=TaskObject.CONTAINER)
        world_T_object = self.placed_object.global_pose.to_np()
        world_T_object[:3, 3] = container.global_pose.to_np()[:3, 3] + [0.0, 0.0, 0.2]
        for _ in range(20):
            self.placed_object.parent_connection.origin = (
                HomogeneousTransformationMatrix3Dimensional(
                    world_T_object, reference_frame=self.task.world.root
                )
            )
            world_T_object[2, 3] -= self.placed_object_gap_to_the_container() - gap

    def placed_object_gap_to_the_container(self) -> float:
        """
        :return: How far the placed object's geoms lie from the container's in
            RoboCasa's environment, once it took the world's current state.
        """
        RoboCasaSuccessCondition(environment=self.environment).take(step=self.step())
        model, data = self.environment.sim.model, self.environment.sim.data
        return min(
            mujoco.mj_geomDistance(
                model._model, data._data, object_geom, geom, 1.0, None
            )
            for object_geom in self.contact_geoms(body_name=TaskObject.OBJECT)
            for geom in self.contact_geoms(body_name=TaskObject.CONTAINER)
        )

    def contact_geoms(self, *, body_name: str) -> list[int]:
        """
        :return: The ids of the geoms RoboCasa checks contacts of for its object whose
            body is named ``body_name``.
        """
        model = self.environment.sim.model
        body = model.body_name2id(body_name)
        [name] = [
            name
            for name, body_id in self.environment.obj_body_id.items()
            if body_id == body
        ]
        return [
            model.geom_name2id(geom)
            for geom in self.environment.objects[name].contact_geoms
        ]

    def step(self, *, touches: tuple[HandTouch, ...] = ()) -> RoboCasaStep:
        """
        :return: The step holding the world's current state, the robot's hand at the
            world's root touching where ``touches`` say.
        """
        return RoboCasaStepReading(
            environment=self.environment, world=self.task.world
        ).read_step(hand=self.task.world.root, touches=touches)

    def touch_on_geom(self, *, geom_name: str, offset: np.ndarray) -> HandTouch:
        """
        :return: A touch of the body holding RoboCasa's geom ``geom_name``, at the
            middle of the geom's bounding box moved by ``offset`` in the kitchen's frame.
        """
        model, data = self.environment.sim.model, self.environment.sim.data
        geom = model.geom_name2id(geom_name)
        middle = (
            data.geom_xpos[geom]
            + data.geom_xmat[geom].reshape(3, 3) @ (model.geom_aabb[geom][:3])
        )
        return HandTouch(
            body_name=model.body_id2name(model.geom_bodyid[geom]),
            position=middle + offset,
        )

    def is_met_after(self, *, steps: list[RoboCasaStep]) -> bool:
        """
        :return: Whether RoboCasa counts the task as done once it went through ``steps``.
        """
        return RoboCasaSuccessCondition(environment=self.environment).is_met_after(
            steps=steps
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
def sink_to_counter() -> ComposedTask:
    """
    A PickPlaceSinkToCounter scene, with its object still in the sink.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    loader = RoboCasaDatasetLoader()
    if not loader.directory.exists():
        pytest.skip("RoboCasa assets not downloaded.")
    environment = loader.build_task_environment(
        task_name="PickPlaceSinkToCounter",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=0,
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


@pytest.fixture
def blender_with_its_lid_on() -> ComposedTask:
    """
    A TurnOnBlender scene: the blender off, its lid on.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    loader = RoboCasaDatasetLoader()
    if not loader.directory.exists():
        pytest.skip("RoboCasa assets not downloaded.")
    environment = loader.build_task_environment(
        task_name="TurnOnBlender",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=0,
    )
    return ComposedTask(
        environment=environment,
        task=loader.load_task_from_environment(environment=environment),
    )


@pytest.fixture
def coffee_machine_with_a_mug() -> ComposedTask:
    """
    A StartCoffeeMachine scene: a mug under the dispenser, the machine off.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    loader = RoboCasaDatasetLoader()
    if not loader.directory.exists():
        pytest.skip("RoboCasa assets not downloaded.")
    environment = loader.build_task_environment(
        task_name="StartCoffeeMachine",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=0,
    )
    return ComposedTask(
        environment=environment,
        task=loader.load_task_from_environment(environment=environment),
    )


def power_button_touch(blender_with_its_lid_on: ComposedTask) -> HandTouch:
    """
    :return: A touch on the middle of the blender's power button.
    """
    blender = blender_with_its_lid_on.environment.blender
    return blender_with_its_lid_on.touch_on_geom(
        geom_name=f"{blender.name}_power_button_main", offset=np.zeros(3)
    )


def start_button_touch(
    coffee_machine_with_a_mug: ComposedTask, *, offset: np.ndarray
) -> HandTouch:
    """
    :return: A touch on the middle of the coffee machine's first start button, moved
        by ``offset``.
    """
    machine = coffee_machine_with_a_mug.environment.coffee_machine
    return coffee_machine_with_a_mug.touch_on_geom(
        geom_name=f"{machine.naming_prefix}{machine._start_button_names[0]}",
        offset=offset,
    )


def lift_the_blender_lid_off(blender_with_its_lid_on: ComposedTask) -> None:
    """
    Raise the blender's lid half a metre, in the world.
    """
    lid = blender_with_its_lid_on.task.world.get_body_by_name(
        name=f"{blender_with_its_lid_on.environment.blender.blender_lid.name}_main"
    )
    world_T_lid = lid.global_pose.to_np()
    world_T_lid[2, 3] += 0.5
    lid.parent_connection.origin = HomogeneousTransformationMatrix3Dimensional(
        world_T_lid, reference_frame=blender_with_its_lid_on.task.world.root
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


def test_an_object_resting_a_hair_above_its_container_meets_the_condition(
    sink_to_counter,
):
    """
    A state read from another simulation can leave a body resting on another a hair
    above it, where RoboCasa's own simulation would have them touch.
    """
    tolerance = RoboCasaSuccessCondition(
        environment=sink_to_counter.environment
    ).contact_tolerance
    sink_to_counter.set_placed_object_above_the_container(gap=tolerance / 2)

    assert sink_to_counter.is_met(hand=sink_to_counter.task.world.root)


def test_an_object_held_above_its_container_does_not_meet_the_condition(
    sink_to_counter,
):
    tolerance = RoboCasaSuccessCondition(
        environment=sink_to_counter.environment
    ).contact_tolerance
    sink_to_counter.set_placed_object_above_the_container(gap=2 * tolerance)

    assert not sink_to_counter.is_met(hand=sink_to_counter.task.world.root)


def test_a_toaster_lever_pushed_to_the_end_of_its_slide_meets_the_condition(
    toaster_with_bread,
):
    push_the_toaster_lever_down(toaster_with_bread)

    assert toaster_with_bread.is_met(hand=toaster_with_bread.task.world.root)


def test_a_toaster_lever_left_up_does_not_meet_the_condition(toaster_with_bread):
    assert not toaster_with_bread.is_met(hand=toaster_with_bread.task.world.root)


def test_a_blender_button_pressed_and_released_meets_the_condition(
    blender_with_its_lid_on,
):
    button = power_button_touch(blender_with_its_lid_on)

    assert blender_with_its_lid_on.is_met_after(
        steps=[
            blender_with_its_lid_on.step(touches=(button,)),
            blender_with_its_lid_on.step(),
        ]
    )


def test_a_blender_button_pressed_and_never_released_does_not_meet_the_condition(
    blender_with_its_lid_on,
):
    button = power_button_touch(blender_with_its_lid_on)

    assert not blender_with_its_lid_on.is_met_after(
        steps=[blender_with_its_lid_on.step(touches=(button,))]
    )


def test_a_blender_without_its_lid_does_not_meet_the_condition_however_pressed(
    blender_with_its_lid_on,
):
    button = power_button_touch(blender_with_its_lid_on)
    lift_the_blender_lid_off(blender_with_its_lid_on)

    assert not blender_with_its_lid_on.is_met_after(
        steps=[
            blender_with_its_lid_on.step(touches=(button,)),
            blender_with_its_lid_on.step(),
        ]
    )


def test_a_coffee_machine_start_button_touched_meets_the_condition(
    coffee_machine_with_a_mug,
):
    button = start_button_touch(coffee_machine_with_a_mug, offset=np.zeros(3))

    assert coffee_machine_with_a_mug.is_met_after(
        steps=[
            coffee_machine_with_a_mug.step(touches=(button,)),
            coffee_machine_with_a_mug.step(),
        ]
    )


def test_a_touch_on_the_coffee_machine_beside_its_start_button_does_not_meet_the_condition(
    coffee_machine_with_a_mug,
):
    beside_the_button = start_button_touch(
        coffee_machine_with_a_mug, offset=np.array([0.0, 0.0, 0.05])
    )

    assert not coffee_machine_with_a_mug.is_met_after(
        steps=[
            coffee_machine_with_a_mug.step(touches=(beside_the_button,)),
            coffee_machine_with_a_mug.step(),
        ]
    )


# %% where the robot stands


@pytest.fixture
def navigation() -> ComposedTask:
    """
    A NavigateKitchen scene, whose condition asks where the robot's base stands.
    """
    from robocasa.models.scenes.scene_registry import LayoutType, StyleType

    loader = RoboCasaDatasetLoader()
    if not loader.directory.exists():
        pytest.skip("RoboCasa assets not downloaded.")
    environment = loader.build_task_environment(
        task_name="NavigateKitchen",
        layout_id=LayoutType.LAYOUT001,
        style_id=StyleType.STYLE001,
        seed=0,
    )
    return ComposedTask(
        environment=environment,
        task=loader.load_task_from_environment(environment=environment),
    )


def base_pose_at_the_target(
    composed_task: ComposedTask, *, turned: float
) -> np.ndarray:
    """
    :return: The pose of a base standing where the task sends the robot, turned by
        ``turned`` radians from the way it is to face.
    """
    x, y, _ = composed_task.environment.target_pos
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=x, y=y, yaw=composed_task.environment.target_ori[2] + turned
    ).to_np()


def test_a_base_standing_and_facing_as_asked_meets_the_condition(navigation):
    pose = base_pose_at_the_target(navigation, turned=0.0)

    assert navigation.is_met_after(steps=[replace(navigation.step(), base_pose=pose)])


def test_a_base_standing_as_asked_but_facing_away_does_not_meet_the_condition(
    navigation,
):
    pose = base_pose_at_the_target(navigation, turned=np.pi / 2)

    assert not navigation.is_met_after(
        steps=[replace(navigation.step(), base_pose=pose)]
    )


def test_a_base_where_the_robot_starts_does_not_meet_the_condition(navigation):
    pose = navigation.task.robot_base_pose.to_np()

    assert not navigation.is_met_after(
        steps=[replace(navigation.step(), base_pose=pose)]
    )


def test_robocasas_robot_takes_both_the_base_and_the_hand_of_a_step(navigation):
    """
    The world's robot has other proportions than RoboCasa's, so its hand is elsewhere
    above its base.
    """
    pose = base_pose_at_the_target(navigation, turned=0.3)
    hand_position = pose[:3, 3] + [0.1, 0.4, 0.9]
    condition = RoboCasaSuccessCondition(environment=navigation.environment)

    condition.take(
        step=replace(navigation.step(), base_pose=pose, hand_position=hand_position)
    )

    simulation = navigation.environment.sim
    base = simulation.model.body_name2id(RoboCasaRobotBody.BASE)
    assert np.allclose(simulation.data.body_xpos[base], pose[:3, 3], atol=1e-6)
    assert np.allclose(
        simulation.data.body_xmat[base].reshape(3, 3), pose[:3, :3], atol=1e-6
    )
    assert np.allclose(
        simulation.data.site_xpos[condition.hand_site], hand_position, atol=1e-6
    )
