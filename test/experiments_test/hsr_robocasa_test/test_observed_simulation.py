"""
Tests of :mod:`experiments.hsr_robocasa.observed_simulation` and of what a robot's hand
touches in it: a box dropped onto a floor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.observed_simulation import (
    ObservedMujocoSim,
    SimulationStepObserver,
)
from experiments.hsr_robocasa.success_condition import HandContacts

# %% a box above a floor


def box_body(*, name: str, scale: Scale) -> Body:
    """
    :return: A body named ``name`` that collides as a box of ``scale``.
    """
    body = Body(name=PrefixedName(name=name))
    geometry = ShapeCollection(
        shapes=[
            Box(
                origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    reference_frame=body
                ),
                scale=scale,
            )
        ],
        reference_frame=body,
    )
    body.collision, body.visual = geometry, geometry
    return body


@pytest.fixture
def box_above_a_floor() -> World:
    """
    A box free to fall 20 cm onto a floor fixed to the root.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        floor = box_body(name="floor", scale=Scale(x=1.0, y=1.0, z=0.1))
        world.add_connection(connection=FixedConnection(parent=root, child=floor))
        box = box_body(name="box", scale=Scale(x=0.1, y=0.1, z=0.1))
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=0.3, reference_frame=root
                ),
            )
        )
    return world


@dataclass(kw_only=True)
class StepCounting(SimulationStepObserver):
    """
    Counts the steps it is shown and whether it was closed.
    """

    steps_shown: int = 0
    """
    How many steps it was shown.
    """

    closed: bool = field(default=False)
    """
    Whether it was closed.
    """

    def observe_step(self, *, simulator: MujocoSimulator) -> None:
        self.steps_shown += 1

    def close(self) -> None:
        self.closed = True


# %% the observed simulation


def test_an_observed_simulation_shows_every_observer_each_step_and_closes_them(
    box_above_a_floor,
):
    observers = [StepCounting(), StepCounting()]
    simulation = ObservedMujocoSim(
        observers=observers, world=box_above_a_floor, headless=True
    )
    simulation.start_stepped_simulation()
    for _ in range(5):
        simulation.step_simulation(duration=timedelta(milliseconds=10))
    simulation.stop_simulation()

    assert [(observer.steps_shown, observer.closed) for observer in observers] == [
        (5, True),
        (5, True),
    ]


# %% what the hand touches


def test_a_hand_resting_on_the_floor_touches_the_floor(box_above_a_floor):
    simulation = ObservedMujocoSim(observers=[], world=box_above_a_floor, headless=True)
    simulation.start_stepped_simulation()
    simulation.step_simulation(duration=timedelta(seconds=1))

    touches = HandContacts(hand_bodies=frozenset({"box"})).touches(
        simulator=simulation.simulator
    )
    simulation.stop_simulation()

    assert {touch.body_name for touch in touches} == {"floor"}


def test_a_hand_resting_on_the_floor_touches_it_at_the_floors_top(box_above_a_floor):
    floor = box_above_a_floor.get_body_by_name(name="floor")
    floor_top = (
        floor.collision.bounding_box_collection_in_frame(
            reference_frame=box_above_a_floor.root
        )
        .bounding_box()
        .max_z
    )
    simulation = ObservedMujocoSim(observers=[], world=box_above_a_floor, headless=True)
    simulation.start_stepped_simulation()
    simulation.step_simulation(duration=timedelta(seconds=1))

    touches = HandContacts(hand_bodies=frozenset({"box"})).touches(
        simulator=simulation.simulator
    )
    simulation.stop_simulation()

    assert [touch.position[2] for touch in touches] == pytest.approx(
        [floor_top] * len(touches), abs=0.002
    )


def test_a_hand_in_the_air_touches_nothing(box_above_a_floor):
    simulation = ObservedMujocoSim(observers=[], world=box_above_a_floor, headless=True)
    simulation.start_stepped_simulation()
    simulation.step_simulation(duration=timedelta(milliseconds=10))

    touches = HandContacts(hand_bodies=frozenset({"box"})).touches(
        simulator=simulation.simulator
    )
    simulation.stop_simulation()

    assert touches == ()
