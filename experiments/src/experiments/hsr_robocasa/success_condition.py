"""
RoboCasa's own success condition of a kitchen task, judged on the world the task was
loaded into, over the steps of a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property

import mujoco
import numpy as np
from typing_extensions import Any

from experiments.hsr_robocasa.observed_simulation import SimulationStepObserver
from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.adapters.robocasa_dataset.joint_positions import (
    RoboCasaJointPositions,
    SharedJoint,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

# %% RoboCasa's robot


class RoboCasaRobotBody(StrEnum):
    """
    The bodies of RoboCasa's robot, by the names its simulation gives them.
    """

    BASE = "mobilebase0_base"
    """
    The mobile base, whose place RoboCasa's conditions on where the robot stands measure.
    """


# %% one step


@dataclass(kw_only=True)
class HandTouch:
    """
    A place where the world's robot's hand touches a body that is not part of it.
    """

    body_name: str
    """
    The name of the body touched.
    """

    position: np.ndarray
    """
    Where the hand touches it, in the kitchen's frame.
    """


@dataclass(kw_only=True)
class RoboCasaStep:
    """
    What RoboCasa's environment holds for one of its steps, read from the world the
    task was loaded into.
    """

    positions: dict[int, float]
    """
    The values of the environment's positions, by where its simulation keeps them: of
    the joints it shares with the world and of the free joints of its loose bodies.
    """

    hand_position: np.ndarray
    """
    Where the world's robot's hand stands, in the kitchen's frame.
    """

    touches: tuple[HandTouch, ...] = ()
    """
    Where the world's robot's hand touches other bodies.
    """

    base_pose: np.ndarray | None = None
    """
    Where the world's robot's base stands, as a homogeneous transformation in the
    kitchen's frame, or ``None`` if the step does not say.
    """


# %% reading a step from the world


@dataclass(kw_only=True)
class RoboCasaStepReading:
    """
    Reads the steps of RoboCasa's environment from the world the task was loaded into.
    """

    environment: Any
    """
    The RoboCasa environment the task was composed in.
    """

    world: World
    """
    The world the task was loaded into.
    """

    @cached_property
    def shared_joints(self) -> list[SharedJoint]:
        """
        The joints the environment shares with :attr:`world`.
        """
        return RoboCasaJointPositions(environment=self.environment).shared_joints(
            world=self.world
        )

    @cached_property
    def loose_bodies(self) -> dict[int, Body]:
        """
        The bodies of :attr:`world` that the environment holds by a free joint, such as
        the task's objects and a blender's lid, by where the environment keeps the
        joint's position.
        """
        model = self.environment.sim.model
        bodies_by_name = {body.name.name: body for body in self.world.bodies}
        loose = {}
        for joint in range(model.njnt):
            if model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            body = bodies_by_name.get(model.body_id2name(model.jnt_bodyid[joint]))
            if body is not None:
                loose[int(model.jnt_qposadr[joint])] = body
        return loose

    def read_step(
        self,
        *,
        hand: KinematicStructureEntity,
        base: KinematicStructureEntity | None = None,
        touches: tuple[HandTouch, ...] = (),
    ) -> RoboCasaStep:
        """
        :param hand: The frame of the world's robot's hand.
        :param base: The frame of the world's robot's base, or ``None`` to leave out
            where it stands.
        :param touches: Where the hand touches other bodies.
        :return: The step holding the current state of :attr:`world`.
        """
        positions = {
            joint.position_address: joint.direction * joint.connection.position
            for joint in self.shared_joints
        }
        for address, body in self.loose_bodies.items():
            world_T_body = body.global_pose.to_np()
            orientation = np.zeros(4)
            mujoco.mju_mat2Quat(orientation, world_T_body[:3, :3].flatten())
            for offset, value in enumerate(
                np.concatenate([world_T_body[:3, 3], orientation])
            ):
                positions[address + offset] = float(value)
        return RoboCasaStep(
            positions=positions,
            hand_position=hand.global_pose.to_np()[:3, 3],
            touches=touches,
            base_pose=None if base is None else base.global_pose.to_np(),
        )


# %% recording a run


@dataclass(kw_only=True)
class HandContacts:
    """
    What a robot's hand touches in a MuJoCo simulation of the world it is in.
    """

    hand_bodies: frozenset[str]
    """
    The names of the bodies of the hand, whose touches count as the hand's.
    """

    def touches(self, *, simulator: MujocoSimulator) -> tuple[HandTouch, ...]:
        """
        :return: Where the hand touches bodies that are not the hand's, in the
            simulation's current step.
        """
        model, data = simulator._mj_model, simulator._mj_data
        touches = []
        for contact in data.contact[: data.ncon]:
            names = {
                mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom]
                )
                for geom in (contact.geom1, contact.geom2)
            }
            if not names & self.hand_bodies:
                continue
            touches.extend(
                HandTouch(body_name=name, position=np.array(contact.pos))
                for name in names - self.hand_bodies
            )
        return tuple(touches)


@dataclass(kw_only=True)
class RoboCasaRunRecorder(SimulationStepObserver):
    """
    Records a :class:`RoboCasaStep` after every step of the simulation of a run.
    """

    reading: RoboCasaStepReading
    """
    How a step is read from the world.
    """

    hand: KinematicStructureEntity
    """
    The frame of the world's robot's hand.
    """

    base: KinematicStructureEntity
    """
    The frame of the world's robot's base.
    """

    hand_contacts: HandContacts
    """
    What the robot's hand touches.
    """

    steps: list[RoboCasaStep] = field(default_factory=list)
    """
    The steps recorded so far, in order.
    """

    def observe_step(self, *, simulator: MujocoSimulator) -> None:
        self.steps.append(
            self.reading.read_step(
                hand=self.hand,
                base=self.base,
                touches=self.hand_contacts.touches(simulator=simulator),
            )
        )


# %% RoboCasa's gripper touching what the hand touched


@dataclass(kw_only=True)
class ContactsInStep:
    """
    RoboCasa's contact check for one replayed step: its robot's gripper touches what
    the world's robot's hand touched, and everything else touches as in RoboCasa's own
    simulation.
    """

    environment: Any
    """
    The RoboCasa environment the step is replayed in.
    """

    step: RoboCasaStep
    """
    The step replayed.
    """

    touch_tolerance: float = 0.003
    """
    How far, in metres, a touch may lie outside a geom's bounding box and still count
    as touching that geom, since a contact lies between the two surfaces.
    """

    def __call__(self, geoms_1: Any, geoms_2: Any = None) -> bool:
        """
        :param geoms_1: A geom name, a list of them or a RoboCasa model.
        :param geoms_2: The same, or ``None`` for any geom.
        :return: Whether a geom of ``geoms_1`` touches one of ``geoms_2``.
        """
        gripper = self.environment.robots[0].gripper["right"]
        if geoms_1 is not gripper and geoms_2 is not gripper:
            return type(self.environment).check_contact(
                self.environment, geoms_1, geoms_2
            )
        other = geoms_2 if geoms_1 is gripper else geoms_1
        if other is None:
            return bool(self.step.touches)
        return any(
            self.is_on_geom(touch=touch, geom=geom)
            for geom in self.geom_ids(geoms=other)
            for touch in self.step.touches
        )

    def geom_ids(self, *, geoms: Any) -> list[int]:
        """
        :param geoms: A geom name, a list of them or a RoboCasa model.
        :return: The ids of those geoms in the environment's model.
        """
        if isinstance(geoms, str):
            names = [geoms]
        elif isinstance(geoms, list):
            names = geoms
        else:
            names = geoms.contact_geoms
        return [self.environment.sim.model.geom_name2id(name) for name in names]

    def is_on_geom(self, *, touch: HandTouch, geom: int) -> bool:
        """
        :return: Whether ``touch`` is on the body holding ``geom`` and within
            :attr:`touch_tolerance` of the geom's bounding box.
        """
        model, data = self.environment.sim.model, self.environment.sim.data
        if touch.body_name != model.body_id2name(model.geom_bodyid[geom]):
            return False
        geom_position = data.geom_xmat[geom].reshape(3, 3).T @ (
            touch.position - data.geom_xpos[geom]
        )
        box = model.geom_aabb[geom]
        return bool(
            np.all(np.abs(geom_position - box[:3]) <= box[3:] + self.touch_tolerance)
        )


# %% the condition


@dataclass(kw_only=True)
class RoboCasaSuccessCondition:
    """
    The success condition RoboCasa states for a kitchen task, decided by RoboCasa itself
    once its environment went through the steps of a run, its fixtures updating their
    state after each, as after each of RoboCasa's own steps.

    The environment's robot stands in for the world's robot by where its base stands, by
    the position of its hand and by what its hand touches.
    """

    environment: Any
    """
    The reset RoboCasa environment the task was composed in. Its fixtures keep the state
    the steps leave them in.
    """

    contact_tolerance: float = 1e-4
    """
    How far apart, in metres, two geoms may lie and still touch: a state read from
    another simulation can leave a body resting on another a hair above it.
    """

    def is_met(self, *, world: World, hand: KinematicStructureEntity) -> bool:
        """
        :param world: The world the task was loaded into, in the state to judge.
        :param hand: The frame of the robot's hand that RoboCasa's conditions on the
            gripper, such as keeping clear of a placed object, measure from.
        :return: Whether RoboCasa counts the task as done once the environment reaches
            the state of ``world`` in one step, the hand touching nothing.
        """
        reading = RoboCasaStepReading(environment=self.environment, world=world)
        return self.is_met_after(steps=[reading.read_step(hand=hand)])

    def is_met_after(self, *, steps: list[RoboCasaStep]) -> bool:
        """
        :param steps: The steps of a run, in order, ending in the state to judge.
        :return: Whether RoboCasa counts the task as done once the environment went
            through ``steps``.
        """
        for step in steps:
            self.take(step=step)
        return bool(self.environment._check_success())

    def take(self, *, step: RoboCasaStep) -> None:
        """
        Bring the environment into the state of ``step`` and let its fixtures update
        their state, RoboCasa's robot's gripper touching what ``step``'s hand touches
        and geoms within :attr:`contact_tolerance` of each other touching.
        """
        model = self.environment.sim.model
        model.geom_margin[:] = np.maximum(model.geom_margin, self.contact_tolerance)
        positions = self.environment.sim.data.qpos
        for address, value in step.positions.items():
            positions[address] = value
        if step.base_pose is None:
            self.move_hand_to(position=step.hand_position, moved_body=self.robot_root)
        else:
            self.move_base_to(pose=step.base_pose)
            self.move_hand_to(position=step.hand_position, moved_body=self.arm_mount)
        self.environment.sim.forward()
        self.environment.check_contact = ContactsInStep(
            environment=self.environment, step=step
        )
        self.environment.update_state()
        del self.environment.check_contact

    # %% placing RoboCasa's robot

    @property
    def hand_site(self) -> int:
        """
        The id of the site RoboCasa's conditions on the gripper measure from.
        """
        return self.environment.robots[0].eef_site_id["right"]

    @cached_property
    def bodies_up_to_the_hand(self) -> list[int]:
        """
        The ids of the bodies of the environment's robot from its root to its hand.
        """
        model = self.environment.sim.model
        body = model.site_bodyid[self.hand_site]
        bodies = [body]
        while model.body_parentid[body] != 0:
            body = model.body_parentid[body]
            bodies.append(body)
        return bodies[::-1]

    @property
    def robot_root(self) -> int:
        """
        The id of the body that carries the whole of the environment's robot.
        """
        return self.bodies_up_to_the_hand[0]

    @property
    def arm_mount(self) -> int:
        """
        The id of the body on the base of the environment's robot that carries its arm.
        """
        base = self.environment.sim.model.body_name2id(RoboCasaRobotBody.BASE)
        return self.bodies_up_to_the_hand[self.bodies_up_to_the_hand.index(base) + 1]

    def move_base_to(self, *, pose: np.ndarray) -> None:
        """
        Move the environment's robot as a whole so that its base stands at ``pose``, a
        homogeneous transformation in the kitchen's frame.
        """
        self.environment.sim.forward()
        model, data = self.environment.sim.model, self.environment.sim.data
        base = model.body_name2id(RoboCasaRobotBody.BASE)
        root_rotation = data.body_xmat[self.robot_root].reshape(3, 3)
        base_rotation = data.body_xmat[base].reshape(3, 3)
        base_in_root = root_rotation.T @ (
            data.body_xpos[base] - data.body_xpos[self.robot_root]
        )
        new_root_rotation = pose[:3, :3] @ base_rotation.T @ root_rotation
        model.body_pos[self.robot_root] = pose[:3, 3] - new_root_rotation @ base_in_root
        mujoco.mju_mat2Quat(
            model.body_quat[self.robot_root], new_root_rotation.flatten()
        )

    def move_hand_to(self, *, position: np.ndarray, moved_body: int) -> None:
        """
        Move ``moved_body`` of the environment's robot with all it carries, without
        turning or bending it, so that the hand RoboCasa's conditions measure from is at
        ``position``.
        """
        self.environment.sim.forward()
        model, data = self.environment.sim.model, self.environment.sim.data
        parent_rotation = data.body_xmat[model.body_parentid[moved_body]].reshape(3, 3)
        model.body_pos[moved_body] += parent_rotation.T @ (
            position - data.site_xpos[self.hand_site]
        )
