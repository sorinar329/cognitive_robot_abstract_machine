"""
The joints of RoboCasa's fixtures, as RoboCasa's simulation and a world loaded from it
each hold them.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

# %% which way a joint runs


@dataclass(kw_only=True)
class RoboCasaJointRange:
    """
    The range of a joint of one of RoboCasa's fixtures, as RoboCasa states it.

    RoboCasa closes every fixture at zero, at either end of the range, where a world
    closes a door or a drawer at its joint's lower limit.
    """

    lower: float
    """
    The lower end of the range.
    """

    upper: float
    """
    The upper end of the range.
    """

    @property
    def closes_at_upper_limit(self) -> bool:
        """
        Whether RoboCasa closes the fixture at the upper end of the range, so that a
        world runs the joint the other way.
        """
        return self.upper == 0.0 and self.lower < 0.0

    @property
    def direction_in_world(self) -> float:
        """
        ``1`` where a world runs the joint the way RoboCasa does, ``-1`` where it runs
        it the other way.
        """
        return -1.0 if self.closes_at_upper_limit else 1.0


# %% one joint, in both


@dataclass(kw_only=True)
class SharedJoint:
    """
    A joint that a RoboCasa environment's simulation and a world loaded from it both
    have.
    """

    connection: ActiveConnection1DOF
    """
    The joint in the world.
    """

    position_address: int
    """
    Where the simulation keeps the joint's position.
    """

    direction: float
    """
    The joint's :attr:`RoboCasaJointRange.direction_in_world`.
    """


# %% copying positions


@dataclass(kw_only=True)
class RoboCasaJointPositions:
    """
    The positions of the joints a RoboCasa environment's simulation shares with a world
    loaded from it, each in the direction its holder runs the joint.
    """

    environment: Any
    """
    The RoboCasa environment whose simulation holds the joints.
    """

    def copy_to_world(self, *, world: World) -> None:
        """
        Set every joint ``world`` shares with the simulation to where the simulation
        holds it.
        """
        positions = self.environment.sim.data.qpos
        for joint in self.shared_joints(world=world):
            joint.connection.position = joint.direction * float(
                positions[joint.position_address]
            )

    def copy_to_environment(self, *, world: World) -> None:
        """
        Set every joint the simulation shares with ``world`` to where ``world`` holds
        it.
        """
        positions = self.environment.sim.data.qpos
        for joint in self.shared_joints(world=world):
            positions[joint.position_address] = (
                joint.direction * joint.connection.position
            )

    def shared_joints(self, *, world: World) -> list[SharedJoint]:
        """
        :return: The joints of ``world`` that the simulation has too, by name.
        """
        model = self.environment.sim.model
        joint_ids = {model.joint_id2name(joint): joint for joint in range(model.njnt)}
        shared = []
        for connection in world.connections:
            joint = joint_ids.get(connection.name.name)
            if joint is None or not isinstance(connection, ActiveConnection1DOF):
                continue
            lower, upper = model.jnt_range[joint]
            shared.append(
                SharedJoint(
                    connection=connection,
                    position_address=int(model.jnt_qposadr[joint]),
                    direction=RoboCasaJointRange(
                        lower=float(lower), upper=float(upper)
                    ).direction_in_world,
                )
            )
        return shared
