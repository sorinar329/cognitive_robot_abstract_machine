"""
RoboCasa's TurnOnToaster, performed by the HSR in MuJoCo: push down the lever of the
toaster RoboCasa puts a slice of bread in.

Run it with::

    python -m experiments.hsr_robocasa.turn_on_toaster [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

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
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.robots.hsrb import HSRBGripper
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.robocasa_task import HSRRoboCasaTask

with robocasa_version_assertions_relaxed():
    from robocasa.models.fixtures import FixtureType

# %% the toaster's controls


class ToasterControl(StrEnum):
    """
    The words RoboCasa finds a toaster's controls by in the names of their joints.
    """

    LEVER = "lever"
    """
    The lever that lowers the bread and turns the toaster on.
    """


# %% the task


@dataclass(kw_only=True)
class TurnOnToaster(HSRRoboCasaTask):
    """
    Push the lever of the toaster RoboCasa picks down to the end of its slide, with the
    hand level, pointing at the toaster, and its closed fingers resting on the lever's
    tab from above.
    """

    finger_clearance: float = 0.005
    """
    How far, in metres, the fingertips stay before the toaster's front while they press.
    """

    counter_clearance: float = 0.05
    """
    How far, in metres, before the counter's front the fingertips rise to the lever's
    height, before the hand reaches over the counter.
    """

    approach_height: float = 0.03
    """
    How far, in metres, above the lever's tab the fingers come in before they press.
    """

    press_depth: float = 0.003
    """
    How far, in metres, below where the tab ends its slide the fingers aim, so that the
    lever's end, not the arm's tolerance, ends the press.
    """

    @property
    def faced_fixture(self) -> Body:
        """
        The counter RoboCasa puts the toaster on.
        """
        counter = self.environment.get_fixture(
            FixtureType.COUNTER, ref=self.environment.toaster
        )
        return self.task.world.get_body_by_name(name=counter.root_body)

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

    def toaster_in(self, *, world: World) -> Body:
        """
        :return: The body of the toaster RoboCasa picks.
        """
        return world.get_body_by_name(name=self.environment.toaster.root_body)

    def lever_in(self, *, world: World) -> ActiveConnection1DOF:
        """
        :return: The slide of the toaster's lever, pushed down towards its upper limit.
        """
        prefix = self.environment.toaster.naming_prefix
        [lever] = [
            connection
            for connection in world.connections
            if connection.name.name.startswith(prefix)
            and ToasterControl.LEVER in connection.name.name
        ]
        return lever

    def tab_in(
        self, *, lever: ActiveConnection1DOF, world: World
    ) -> VolumetricBoundingBox:
        """
        :return: The box, in the kitchen's frame, around the part of ``lever`` standing
            out furthest towards the HSR: the tab a finger pushes down.
        """
        boxes = [
            ShapeCollection(shapes=[shape], reference_frame=lever.child)
            .bounding_box_collection_in_frame(reference_frame=world.root)
            .bounding_box()
            for shape in lever.child.collision.shapes
        ]
        return min(
            boxes,
            key=lambda box: min(
                float(np.dot([x, y], self.facing))
                for x in (box.min_x, box.max_x)
                for y in (box.min_y, box.max_y)
            ),
        )

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Park the arm, stand in front of the lever, close the hand, raise it before the
        counter, reach over the counter above the lever's tab and push the tab down to
        the end of its slide.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        lever = self.lever_in(world=world)
        tab = self.tab_in(lever=lever, world=world)
        with world.reset_state_context():
            lever.position = lever.dof.limits.upper.position
            pressed_tab = self.tab_in(lever=lever, world=world)
            arm.end_effector.get_joint_state_by_type(
                state_type=GripperState.CLOSE
            ).apply_to(world=world)
            fingertips = self.closed_fingertips(gripper=arm.end_effector)
        toaster_front = self.extent_along_heading(
            body=self.toaster_in(world=world), world=world
        ).nearest
        centre = np.array(
            [(tab.min_x + tab.max_x) / 2, (tab.min_y + tab.max_y) / 2, tab.max_z]
        )
        counter_front = self.extent_along_heading(
            body=self.faced_fixture, world=world
        ).nearest
        across = centre[:2] - float(np.dot(centre[:2], self.facing)) * self.facing
        hand_xy = (
            across
            + (toaster_front - self.finger_clearance - fingertips.max_z) * self.facing
        )
        raised_xy = (
            across
            + (counter_front - self.counter_clearance - fingertips.max_z) * self.facing
        )
        approach_height = tab.max_z + fingertips.max_x + self.approach_height
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    ParkArmsAction(arms=robot.all_arms),
                    NavigateAction(
                        planar_goal_pose=self.standing_pose_facing(
                            point=Point3Dimensional(
                                x=centre[0],
                                y=centre[1],
                                z=centre[2],
                                reference_frame=world.root,
                            ),
                            world=world,
                        )
                    ),
                    SetGripperAction(
                        gripper_configuration=arm.end_effector.default_configuration(
                            state_type=GripperState.CLOSE
                        )
                    ),
                    MoveManipulatorAction(
                        arm=arm,
                        goal_pose=self.pressing_hand_pose(
                            xy=raised_xy, height=approach_height, world=world
                        ),
                    ),
                    MoveManipulatorAction(
                        arm=arm,
                        goal_pose=self.pressing_hand_pose(
                            xy=hand_xy, height=approach_height, world=world
                        ),
                    ),
                    MoveManipulatorAction(
                        arm=arm,
                        goal_pose=self.pressing_hand_pose(
                            xy=hand_xy,
                            height=pressed_tab.max_z
                            + fingertips.max_x
                            - self.press_depth,
                            world=world,
                        ),
                        allow_gripper_collision=True,
                    ),
                ]
            )
        )
        return statechart

    @staticmethod
    def closed_fingertips(*, gripper: HSRBGripper) -> VolumetricBoundingBox:
        """
        :return: The box around both fingertips in the frame of the gripper's tool, as
            they stand now.
        """
        thumb, finger = gripper.fingertips.both
        return (
            thumb.collision.bounding_box_collection_in_frame(
                reference_frame=gripper.tool_frame
            )
            .merge(
                other=finger.collision.bounding_box_collection_in_frame(
                    reference_frame=gripper.tool_frame
                )
            )
            .bounding_box()
        )

    def pressing_hand_pose(
        self, *, xy: np.ndarray, height: float, world: World
    ) -> Pose3Dimensional:
        """
        :return: The pose of the hand's tool frame at ``xy`` and ``height`` in the
            kitchen's frame, pointing along :attr:`heading`, with the fingers side by
            side and the tool frame's x axis pointing down.
        """
        down = np.array([0.0, 0.0, -1.0])
        forward = np.array([*self.facing, 0.0])
        world_T_hand = np.eye(4)
        world_T_hand[:3, 0] = down
        world_T_hand[:3, 1] = np.cross(forward, down)
        world_T_hand[:3, 2] = forward
        world_T_hand[:3, 3] = [*xy, height]
        return HomogeneousTransformationMatrix3Dimensional(
            world_T_hand, reference_frame=world.root
        ).pose


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the bread and its own robot's place with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = TurnOnToaster(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"TurnOnToaster, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
