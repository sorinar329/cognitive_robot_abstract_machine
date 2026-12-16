"""
RoboCasa's own success condition of a kitchen task, judged on the world the task was
loaded into.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from typing_extensions import Any

from semantic_digital_twin.adapters.robocasa_dataset.joint_positions import (
    RoboCasaJointPositions,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% the condition


@dataclass(kw_only=True)
class RoboCasaSuccessCondition:
    """
    The success condition RoboCasa states for a kitchen task, decided by RoboCasa itself
    once the environment the task was composed in holds the state of the world the task
    was loaded into.

    The environment's robot stands in for the world's robot only by the position of its
    hand. RoboCasa's fixtures update their state from that of the world, as after each
    of RoboCasa's own steps, so a toaster whose lever is down counts as on.
    """

    environment: Any
    """
    The reset RoboCasa environment the task was composed in.
    """

    def is_met(self, *, world: World, hand: KinematicStructureEntity) -> bool:
        """
        :param world: The world the task was loaded into, in the state to judge.
        :param hand: The frame of the robot's hand that RoboCasa's conditions on the
            gripper, such as keeping clear of a placed object, measure from.
        :return: Whether RoboCasa counts the task as done in the state of ``world``.
        """
        RoboCasaJointPositions(environment=self.environment).copy_to_environment(
            world=world
        )
        self.copy_object_poses(world=world)
        self.move_hand_to(position=hand.global_pose.to_np()[:3, 3])
        self.environment.sim.forward()
        self.environment.update_state()
        return bool(self.environment._check_success())

    def copy_object_poses(self, *, world: World) -> None:
        """
        Set the pose of every object of the task to the pose its body has in ``world``.
        """
        for robocasa_object in self.environment.objects.values():
            world_T_object = world.get_body_by_name(
                name=robocasa_object.root_body
            ).global_pose.to_np()
            orientation = np.zeros(4)
            mujoco.mju_mat2Quat(orientation, world_T_object[:3, :3].flatten())
            self.environment.sim.data.set_joint_qpos(
                robocasa_object.joints[0],
                np.concatenate([world_T_object[:3, 3], orientation]),
            )

    def move_hand_to(self, *, position: np.ndarray) -> None:
        """
        Move the environment's robot as a whole, without turning or bending it, so that
        the hand RoboCasa's conditions measure from is at ``position``.
        """
        self.environment.sim.forward()
        model, data = self.environment.sim.model, self.environment.sim.data
        hand_site = self.environment.robots[0].eef_site_id["right"]
        robot_root = model.site_bodyid[hand_site]
        while model.body_parentid[robot_root] != 0:
            robot_root = model.body_parentid[robot_root]
        model.body_pos[robot_root] += position - data.site_xpos[hand_site]
