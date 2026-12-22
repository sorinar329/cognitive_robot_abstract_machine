"""
What the HSR's RoboCasa tasks that press a control of an appliance on the counter share:

standing clear of every fixture, reaching over the counter with the hand closed and
pointing at the appliance, and pressing with the front of its closed fingers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from typing_extensions import Any

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
    SetGripperAction,
)
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask

with robocasa_version_assertions_relaxed():
    from robocasa.models.fixtures import FixtureType

# %% where the hand goes


class FingerSpread(StrEnum):
    """
    How the closed fingers of the HSR's hand stand to each other while it presses.
    """

    SIDE_BY_SIDE = "side_by_side"
    """
    Side by side, across the way the HSR faces; the hand is as wide as both fingers.
    """

    ONE_ABOVE_THE_OTHER = "one_above_the_other"
    """
    One above the other; the hand is only as wide as one finger is thick.
    """


@dataclass(kw_only=True)
class HandPlacement:
    """
    A position the tool frame of the HSR's closed hand moves to, pointing at the
    appliance.
    """

    position: np.ndarray
    """
    Where the tool frame goes, in the kitchen's frame.
    """

    touches_the_appliance: bool
    """
    Whether the fingers touch the appliance on the way there or once there.
    """


# %% pressing a control


@dataclass(kw_only=True)
class HSRPressingTask(HSRRoboCasaTask, ABC):
    """
    A RoboCasa task the HSR performs by pressing a control of an appliance standing on a
    counter, with its hand closed, level and pointing at the appliance.
    """

    counter_clearance: float = 0.05
    """
    How far, in metres, before the counter's front the fingers rise to the height of
    their first placement, before the hand reaches over the counter.
    """

    press_depth: float = 0.006
    """
    How far, in metres, past where the pressed part stops the fingers aim: more than
    :attr:`MoveManipulatorAction.position_threshold`, so that the part's end of travel,
    not the arm's tolerance, ends the press.
    """

    finger_spread: FingerSpread = FingerSpread.SIDE_BY_SIDE
    """
    How the closed fingers stand to each other while the hand presses.
    """

    @property
    @abstractmethod
    def appliance(self) -> Any:
        """
        The RoboCasa fixture whose control the task presses.
        """

    @abstractmethod
    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: The point of the control the HSR stands in line with.
        """

    @abstractmethod
    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        :param world: The world holding the HSR and the kitchen.
        :param fingers: The box around the HSR's closed fingers, in its tool frame.
        :return: Where the hand goes once it reached over the counter, in order.
        """

    @property
    def faced_fixture(self) -> Body:
        """
        The counter RoboCasa puts :attr:`appliance` on.
        """
        counter = self.environment.get_fixture(FixtureType.COUNTER, ref=self.appliance)
        return self.task.world.get_body_by_name(name=counter.root_body)

    def appliance_in(self, *, world: World) -> Body:
        """
        :return: The body of :attr:`appliance`.
        """
        return world.get_body_by_name(name=self.appliance.root_body)

    def standing_pose_facing(
        self, *, point: Point3Dimensional, world: World
    ) -> Pose2Dimensional:
        """
        As :meth:`HSRRoboCasaTask.standing_pose_facing`, moved back along
        :attr:`heading` as far as needed to keep the base :attr:`base_clearance` before
        every fixture it would stand in front of, such as a fridge beside the counter
        that stands out further.
        """
        pose = super().standing_pose_facing(point=point, world=world)
        robot = self.robot_in(world=world)
        base_box = robot.mobile_base.root.collision.bounding_box_collection_in_frame(
            reference_frame=robot.root
        ).bounding_box()
        position = np.array([float(pose.position.x), float(pose.position.y)])
        left = np.array([-self.facing[1], self.facing[0]])
        across = float(np.dot(position, left))
        ahead = float(np.dot(position, self.facing))
        robot_bodies = set(
            world.get_kinematic_structure_entities_of_branch(root=robot.root)
        )
        intrusion = 0.0
        for body in world.bodies:
            if body in robot_bodies or not body.has_collision():
                continue
            box = body.collision.bounding_box_collection_in_frame(
                reference_frame=world.root
            ).bounding_box()
            if box.min_z >= base_box.max_z or box.max_z <= base_box.min_z:
                continue
            sideways = [
                float(np.dot([x, y], left))
                for x in (box.min_x, box.max_x)
                for y in (box.min_y, box.max_y)
            ]
            if (
                max(sideways) <= across + base_box.min_y
                or min(sideways) >= across + base_box.max_y
            ):
                continue
            extent = self.extent_along_heading(body=body, world=world)
            if extent.farthest <= ahead:
                continue
            intrusion = max(
                intrusion,
                ahead + base_box.max_x + self.base_clearance - extent.nearest,
            )
        x, y = position - intrusion * self.facing
        return Pose2Dimensional.from_xy_yaw(
            x=x, y=y, yaw=self.heading, reference_frame=world.root
        )

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Park the arm, stand in line with :meth:`pressed_point`, close the hand, raise it
        before the counter, or before its first placement if that is nearer, to the
        height of that placement and move it through :meth:`hand_placements`.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        fingers = self.closed_fingers_in(world=world)
        placements = self.hand_placements(world=world, fingers=fingers)
        first = placements[0].position
        counter_front = self.extent_along_heading(
            body=self.faced_fixture, world=world
        ).nearest
        raised = first + min(
            0.0,
            counter_front
            - self.counter_clearance
            - fingers.max_z
            - float(np.dot(first[:2], self.facing)),
        ) * np.array([*self.facing, 0.0])
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    NavigateAction(
                        planar_goal_pose=self.standing_pose_facing(
                            point=self.pressed_point(world=world), world=world
                        )
                    ),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            state_type=GripperState.CLOSE
                        )
                    ),
                    MoveManipulatorAction(
                        arm=arm,
                        goal_pose=self.pressing_hand_pose(position=raised, world=world),
                    ),
                    *(
                        MoveManipulatorAction(
                            arm=arm,
                            goal_pose=self.pressing_hand_pose(
                                position=placement.position, world=world
                            ),
                            allow_gripper_collision=placement.touches_the_appliance,
                        )
                        for placement in placements
                    ),
                ]
            )
        )
        return statechart

    def closed_fingers_in(self, *, world: World) -> VolumetricBoundingBox:
        """
        :return: The tightest box around the collision meshes of the HSR's fingertips
            once its hand is closed, in the frame of its tool. The world's state is
            left as it was.
        """
        [arm] = self.robot_in(world=world).all_arms
        return self.closed_box_in(
            world=world, bodies=list(arm.end_effector.fingertips.both)
        )

    def closed_hand_in(self, *, world: World) -> VolumetricBoundingBox:
        """
        :return: The tightest box around the collision meshes of the HSR's whole hand
            once it is closed, in the frame of its tool. The world's state is left as
            it was.
        """
        [arm] = self.robot_in(world=world).all_arms
        return self.closed_box_in(
            world=world,
            bodies=[
                entity
                for entity in world.get_kinematic_structure_entities_of_branch(
                    root=arm.end_effector.root
                )
                if isinstance(entity, Body) and entity.collision.shapes
            ],
        )

    def closed_box_in(
        self, *, world: World, bodies: list[Body]
    ) -> VolumetricBoundingBox:
        """
        :return: The tightest box around the collision meshes of ``bodies`` once the
            HSR's hand is closed, in the frame of its tool. The world's state is left as
            it was.
        """
        [arm] = self.robot_in(world=world).all_arms
        gripper = arm.end_effector
        with world.reset_state_context():
            gripper.get_joint_state_by_type(state_type=GripperState.CLOSE).apply_to(
                world=world
            )
            bounds = np.vstack(
                [
                    shape.mesh_in_frame(target_frame=gripper.tool_frame).bounds
                    for body in bodies
                    for shape in body.collision.shapes
                ]
            )
        return VolumetricBoundingBox.from_array_bounds(
            lower=bounds.min(axis=0),
            upper=bounds.max(axis=0),
            origin=HomogeneousTransformationMatrix3Dimensional(
                reference_frame=gripper.tool_frame
            ),
        )

    def pressing_hand_pose(
        self, *, position: np.ndarray, world: World
    ) -> Pose3Dimensional:
        """
        :return: The pose of the hand's tool frame at ``position`` in the kitchen's
            frame, pointing along :attr:`heading`, its fingers spread as
            :attr:`finger_spread` says: side by side with the tool frame's x axis
            pointing down, or one above the other with its y axis pointing down.
        """
        world_T_hand = np.eye(4)
        world_T_hand[:3, :3] = self.hand_axes
        world_T_hand[:3, 3] = position
        return HomogeneousTransformationMatrix3Dimensional(
            world_T_hand, reference_frame=world.root
        ).pose

    @property
    def hand_axes(self) -> np.ndarray:
        """
        The x, y and z axes of the pressing hand's tool frame, as the columns of a
        rotation matrix in the kitchen's frame; see :meth:`pressing_hand_pose`.
        """
        down = np.array([0.0, 0.0, -1.0])
        forward = np.array([*self.facing, 0.0])
        if self.finger_spread == FingerSpread.SIDE_BY_SIDE:
            return np.column_stack([down, np.cross(forward, down), forward])
        return np.column_stack([np.cross(down, forward), down, forward])

    def leading_extent(
        self, *, box: VolumetricBoundingBox, direction: np.ndarray
    ) -> float:
        """
        :param box: A box in the frame of the hand's tool.
        :return: How far ``box`` reaches from the tool frame along the kitchen-frame
            ``direction``, with the hand held as :meth:`pressing_hand_pose` holds it.
        """
        in_tool = self.hand_axes.T @ direction
        return float(
            sum(
                max(lower * component, upper * component)
                for lower, upper, component in zip(
                    (box.min_x, box.min_y, box.min_z),
                    (box.max_x, box.max_y, box.max_z),
                    in_tool,
                )
            )
        )

    def across(self, *, point: np.ndarray) -> np.ndarray:
        """
        :return: The part of the kitchen-frame ``point``'s x and y across
            :attr:`heading`.
        """
        return point[:2] - float(np.dot(point[:2], self.facing)) * self.facing

    def nearest_along_heading(self, *, box: VolumetricBoundingBox) -> float:
        """
        :return: Where ``box``, given in the kitchen's frame, begins along
            :attr:`heading`.
        """
        return min(
            float(np.dot([x, y], self.facing))
            for x in (box.min_x, box.max_x)
            for y in (box.min_y, box.max_y)
        )


# %% pressing a button and releasing it


@dataclass(kw_only=True)
class HSRButtonPressingTask(HSRPressingTask, ABC):
    """
    Press a button of the appliance with the front of the closed fingers, the gap
    between them in line with the button's middle, and draw them back to release it.
    """

    approach_distance: float = 0.03
    """
    How far, in metres, before the button's face the fingers stop before they press, and
    draw back to after.
    """

    finger_overhang: float = 0.005
    """
    How far, in metres, the lower edge of fingers side by side reaches below the
    button's, so that their front covers the button while staying above what lies
    below it.
    """

    @abstractmethod
    def button_in(self, *, world: World) -> VolumetricBoundingBox:
        """
        :return: The box around the button pressed, in the kitchen's frame.
        """

    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: The middle of the button.
        """
        button = self.button_in(world=world)
        return Point3Dimensional(
            x=(button.min_x + button.max_x) / 2,
            y=(button.min_y + button.max_y) / 2,
            z=(button.min_z + button.max_z) / 2,
            reference_frame=world.root,
        )

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        Before the button, then pressed into it, then drawn back; the gap between the
        fingers in line with the button's middle across, and below its lower edge by
        :attr:`finger_overhang` or at its middle height, as :attr:`finger_spread` says.
        """
        button = self.button_in(world=world)
        across = self.across(
            point=np.array(
                [(button.min_x + button.max_x) / 2, (button.min_y + button.max_y) / 2]
            )
        )
        height = (
            button.min_z - self.finger_overhang + fingers.max_x
            if self.finger_spread == FingerSpread.SIDE_BY_SIDE
            else (button.min_z + button.max_z) / 2
        )
        face = self.nearest_along_heading(box=button)
        before = np.array(
            [
                *(
                    across
                    + (face - self.approach_distance - fingers.max_z) * self.facing
                ),
                height,
            ]
        )
        pressed = np.array(
            [
                *(across + (face + self.press_depth - fingers.max_z) * self.facing),
                height,
            ]
        )
        return [
            HandPlacement(position=before, touches_the_appliance=False),
            HandPlacement(position=pressed, touches_the_appliance=True),
            HandPlacement(position=before, touches_the_appliance=True),
        ]

    def body_box_in(self, *, world: World, body_name: str) -> VolumetricBoundingBox:
        """
        :return: The box around the collision shapes of the appliance's body whose
            name ends in ``body_name``, in the kitchen's frame.
        """
        return (
            world.get_body_by_name(name=f"{self.appliance.naming_prefix}{body_name}")
            .collision.bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
        )
