"""
A MuJoCo simulation whose steps are observed, for a video or a record of the run.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import timedelta

from typing_extensions import Any

from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.adapters.multi_sim import MujocoSim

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
    A MuJoCo simulation that shows each of its observers every step it takes.
    """

    observers: list[SimulationStepObserver]
    """
    The observers, shown each step in this order.
    """

    def __init__(
        self,
        *,
        observers: list[SimulationStepObserver],
        **keyword_arguments: Any,
    ) -> None:
        """
        :param observers: The observers, shown each step in this order.
        :param keyword_arguments: As :class:`MujocoSim` takes them.
        """
        super().__init__(**keyword_arguments)
        self.observers = observers

    def step_simulation(self, *, duration: timedelta) -> None:
        """
        As :meth:`MujocoSim.step_simulation`, then show every observer the step.
        """
        super().step_simulation(duration=duration)
        for observer in self.observers:
            observer.observe_step(simulator=self.simulator)

    def stop_simulation(self) -> None:
        """
        As :meth:`MujocoSim.stop_simulation`, then let every observer finish.
        """
        super().stop_simulation()
        for observer in self.observers:
            observer.close()
