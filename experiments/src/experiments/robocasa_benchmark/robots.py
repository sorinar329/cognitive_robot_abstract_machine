"""
The robots that perform RoboCasa365 kitchen tasks, and what each of them can do.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from krrood.patterns.classproperty import classproperty

from experiments.robocasa_benchmark.capabilities import Capability

# %% robots


@dataclass(kw_only=True)
class RoboCasaRobot(ABC):
    """
    A robot that performs RoboCasa365 kitchen tasks, described by what its body allows.
    """

    @classproperty
    @abstractmethod
    def capabilities(cls) -> frozenset[Capability]:
        """
        What the robot's body allows it to do, whether or not a plan for it exists yet.
        """

    @classproperty
    def floor_standing_height_factor(cls) -> float:
        """
        What the heights of a kitchen's floor-standing fixtures are multiplied by so the
        robot reaches them; ``1.0`` keeps RoboCasa's heights.
        """
        return 1.0


@dataclass(kw_only=True)
class HSRRoboCasaRobot(RoboCasaRobot):
    """
    The Toyota HSR: one arm with five joints on a mobile base with a lift.

    Its lift raises the hand to about 1.34 m, below the 1.39 m at which RoboCasa hangs
    its upper cabinets.
    """

    @classproperty
    def capabilities(cls) -> frozenset[Capability]:
        return frozenset(Capability) - {Capability.REACHING_WALL_MOUNTED_FIXTURES}

    @classproperty
    def floor_standing_height_factor(cls) -> float:
        """
        The lowest factor at which RoboCasa still finds a top drawer, between 0.7 m and
        0.9 m high, in the kitchen layouts the HSR has run in.
        """
        return 0.9
