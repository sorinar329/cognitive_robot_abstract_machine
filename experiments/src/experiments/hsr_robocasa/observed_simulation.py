"""
A MuJoCo simulation whose steps are observed, for a video or a record of the run, and
whose fixtures move on their own between its steps.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import timedelta

from typing_extensions import Any

from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.adapters.multi_sim import MujocoSim

from experiments.hsr_robocasa.fixture_mechanisms import FixtureMechanism

# %% what observes the steps


class SimulationStepObserver(ABC):
    """
    Something that looks at the simulation after each of its steps.
    """

    @abstractmethod
    def observe_step(self, *, simulator: MujocoSimulator) -> None:
        """
        Look at the simulation once the world holds the state of its last step.

        :param simulator: The simulator that steps the simulation.
        """

    def close(self) -> None:
        """
        Finish once the simulation stopped.

        Does nothing unless an observer has something to finish.
        """


# %% the simulation


class ObservedMujocoSim(MujocoSim):
    """
    A MuJoCo simulation that lets its fixtures' mechanisms move them after every step it
    takes, then shows each of its observers the step.
    """

    observers: list[SimulationStepObserver]
    """
    The observers, shown each step in this order.
    """

    fixture_mechanisms: list[FixtureMechanism]
    """
    The mechanisms of the simulated fixtures, moved after each step in this order.
    """

    def __init__(
        self,
        *,
        observers: list[SimulationStepObserver],
        fixture_mechanisms: list[FixtureMechanism] | None = None,
        **keyword_arguments: Any,
    ) -> None:
        """
        :param observers: The observers, shown each step in this order.
        :param fixture_mechanisms: The mechanisms of the simulated fixtures, moved
            after each step in this order; none if not given.
        :param keyword_arguments: As :class:`MujocoSim` takes them.
        """
        super().__init__(**keyword_arguments)
        self.observers = observers
        self.fixture_mechanisms = fixture_mechanisms or []

    def step_simulation(self, *, duration: timedelta) -> None:
        """
        As :meth:`MujocoSim.step_simulation`, then move every fixture mechanism and show
        every observer the step.
        """
        super().step_simulation(duration=duration)
        for mechanism in self.fixture_mechanisms:
            mechanism.move_after_step(simulator=self.simulator)
        for observer in self.observers:
            observer.observe_step(simulator=self.simulator)

    def stop_simulation(self) -> None:
        """
        As :meth:`MujocoSim.stop_simulation`, then let every observer finish.
        """
        super().stop_simulation()
        for observer in self.observers:
            observer.close()
