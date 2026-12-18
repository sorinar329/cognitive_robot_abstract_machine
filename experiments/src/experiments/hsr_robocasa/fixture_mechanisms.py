"""
What RoboCasa's fixtures do on their own, done in our MuJoCo simulation after each of
its steps, as RoboCasa does it after each step of its own simulation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Self

from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF

with robocasa_version_assertions_relaxed():
    from robocasa.models.fixtures.electric_kettle import ElectricKettle

# %% what fixtures do on their own


@dataclass(kw_only=True)
class FixtureMechanism(ABC):
    """
    Something a fixture does on its own while the simulation runs, such as a lid
    springing open once a button released it.
    """

    @abstractmethod
    def move_after_step(self, *, simulator: MujocoSimulator) -> None:
        """
        Move the fixture's joints as its mechanism does, once the world holds the state
        of the simulation's last step.

        :param simulator: The simulator that steps the simulation.
        """


# %% the electric kettle


class ElectricKettlePart(StrEnum):
    """
    The parts of an electric kettle, by the ends of the names RoboCasa gives them.
    """

    SWITCH = "switch"
    """
    The body of the switch under the handle, pressed down to turn the kettle on.
    """

    SWITCH_JOINT = "switch_joint"
    """
    The slide the switch moves down along, towards its upper limit.
    """

    LID = "lid"
    """
    The body of the lid.
    """

    LID_JOINT = "lid_joint"
    """
    The hinge of the lid, shut at its lower limit.
    """

    LID_BUTTON = "button_lid"
    """
    The body of the button on top of the handle that releases the lid.
    """

    LID_BUTTON_JOINT = "button_lid_joint"
    """
    The slide the lid's button moves along, pressed towards its upper limit.
    """


@dataclass(kw_only=True)
class ElectricKettleLidRelease(FixtureMechanism):
    """
    The lid of an electric kettle swinging open once its button is pressed while the lid
    is shut, and held open while it stands nearly fully open, as RoboCasa's
    :class:`ElectricKettle` moves it.
    """

    lid_hinge: ActiveConnection1DOF
    """
    The hinge of the lid, shut at its lower limit and fully open at its upper.
    """

    lid_button: ActiveConnection1DOF
    """
    The slide of the button that releases the lid, pressed towards its upper limit.
    """

    released_from: float = 0.1
    """
    How far the button has to be pressed, as a fraction of its travel, to release the
    lid.
    """

    shut_up_to: float = 0.01
    """
    How far open the lid may stand, as a fraction of its travel, and still count as
    shut, so that pressing the button releases it.
    """

    held_open_from: float = 0.9
    """
    How far open the lid has to stand, as a fraction of its travel, for the kettle to
    hold it fully open.
    """

    release_speed: float = 1.5
    """
    How fast the released lid swings open, in fractions of its travel per second of
    simulated time.
    """

    hold_speed: float = 0.5
    """
    How fast the kettle moves a held lid back to fully open, in fractions of its travel
    per second of simulated time.
    """

    opening_speed: float | None = None
    """
    How fast the lid is swinging open: :attr:`release_speed` or :attr:`hold_speed`, or
    ``None`` while it is not moved.
    """

    last_moved_at: float = 0.0
    """
    The simulated time, in seconds, the lid was last moved at while it swings open.
    """

    @classmethod
    def from_kettle(cls, *, kettle: ElectricKettle, world: World) -> Self:
        """
        :param kettle: RoboCasa's kettle.
        :param world: The world holding the kitchen the kettle stands in.
        :return: The mechanism that opens the kettle's lid in ``world``.
        """
        return cls(
            lid_hinge=world.get_connection_by_name(
                name=f"{kettle.naming_prefix}{ElectricKettlePart.LID_JOINT}"
            ),
            lid_button=world.get_connection_by_name(
                name=f"{kettle.naming_prefix}{ElectricKettlePart.LID_BUTTON_JOINT}"
            ),
        )

    def move_after_step(self, *, simulator: MujocoSimulator) -> None:
        now = simulator.current_simulation_time
        opening = self.opening_in(connection=self.lid_hinge)
        if self.opening_speed == self.hold_speed and opening < self.held_open_from:
            self.opening_speed = None
        if self.opening_speed is not None:
            opening = min(
                1.0, opening + self.opening_speed * (now - self.last_moved_at)
            )
            limits = self.lid_hinge.dof.limits
            simulator.set_joint_value(
                joint_name=self.lid_hinge.name.name,
                value=limits.lower.position
                + opening * (limits.upper.position - limits.lower.position),
            )
            self.last_moved_at = now
            if opening >= 1.0:
                self.opening_speed = None
        if (
            self.opening_in(connection=self.lid_button) > self.released_from
            and opening <= self.shut_up_to
        ):
            self.opening_speed = self.release_speed
            self.last_moved_at = now
        if self.opening_speed is None and opening > self.held_open_from:
            self.opening_speed = self.hold_speed
            self.last_moved_at = now

    def opening_in(self, *, connection: ActiveConnection1DOF) -> float:
        """
        :return: How far ``connection`` stands from its lower limit, as a fraction of
            its travel between its limits, kept between 0 and 1.
        """
        limits = connection.dof.limits
        fraction = (connection.position - limits.lower.position) / (
            limits.upper.position - limits.lower.position
        )
        return min(1.0, max(0.0, fraction))
