"""
Tests of :mod:`experiments.hsr_robocasa.fixture_mechanisms`: a kettle's lid on an
upright hinge, so that gravity does not swing it, and the button that releases it.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.fixture_mechanisms import ElectricKettleLidRelease
from experiments.hsr_robocasa.observed_simulation import ObservedMujocoSim

from .test_observed_simulation import box_body

# %% a lid and its button


@pytest.fixture
def lid_and_button() -> World:
    """
    A kettle fixed to the root, with a lid on an upright hinge opening up to a quarter
    turn and a button sliding sideways up to 2.5 mm, both shut.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        kettle = box_body(name="kettle", scale=Scale(x=0.2, y=0.2, z=0.2))
        world.add_connection(connection=FixedConnection(parent=root, child=kettle))
        lid = box_body(name="lid", scale=Scale(x=0.1, y=0.1, z=0.01))
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                world=world,
                parent=kettle,
                child=lid,
                name=PrefixedName(name="lid_joint"),
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=0.2, reference_frame=kettle
                ),
                dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=0.0, upper_position=1.5708
                ),
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
            )
        )
        button = box_body(name="button", scale=Scale(x=0.01, y=0.01, z=0.01))
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                world=world,
                parent=kettle,
                child=button,
                name=PrefixedName(name="button_lid_joint"),
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.2, z=0.2, reference_frame=kettle
                ),
                dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    lower_position=0.0, upper_position=0.0025
                ),
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.X()
                ),
            )
        )
    return world


@pytest.fixture
def lid_release(lid_and_button) -> ElectricKettleLidRelease:
    """
    The mechanism of :func:`lid_and_button`.
    """
    return ElectricKettleLidRelease(
        lid_hinge=lid_and_button.get_connection_by_name(name="lid_joint"),
        lid_button=lid_and_button.get_connection_by_name(name="button_lid_joint"),
    )


def lid_opening_after(
    *,
    world: World,
    lid_release: ElectricKettleLidRelease,
    steps: int,
    step_duration: timedelta = timedelta(milliseconds=10),
) -> float:
    """
    :return: How far open the lid stands, as a fraction of its travel, once ``world``
        was simulated for ``steps`` steps of ``step_duration`` with ``lid_release``.
    """
    simulation = ObservedMujocoSim(
        observers=[], fixture_mechanisms=[lid_release], world=world, headless=True
    )
    simulation.start_stepped_simulation()
    for _ in range(steps):
        simulation.step_simulation(duration=step_duration)
    simulation.stop_simulation()
    return lid_release.opening_in(connection=lid_release.lid_hinge)


# %% releasing the lid


def test_a_shut_lid_stays_shut_while_its_button_is_not_pressed(
    lid_and_button, lid_release
):
    assert lid_opening_after(
        world=lid_and_button, lid_release=lid_release, steps=100
    ) == pytest.approx(0.0, abs=1e-6)


def test_pressing_the_button_swings_the_lid_fully_open(lid_and_button, lid_release):
    button = lid_release.lid_button
    button.position = button.dof.limits.upper.position

    assert lid_opening_after(
        world=lid_and_button, lid_release=lid_release, steps=100
    ) == pytest.approx(1.0, abs=1e-6)


def test_the_released_lid_swings_open_at_the_release_speed(lid_and_button, lid_release):
    button = lid_release.lid_button
    button.position = button.dof.limits.upper.position
    step_duration = timedelta(milliseconds=10)
    # the first step finds the button pressed, the last one's move shows in the next
    moving_steps = 20

    opening = lid_opening_after(
        world=lid_and_button,
        lid_release=lid_release,
        steps=moving_steps + 2,
        step_duration=step_duration,
    )

    assert opening == pytest.approx(
        lid_release.release_speed * moving_steps * step_duration.total_seconds(),
        abs=lid_release.release_speed * step_duration.total_seconds(),
    )


# %% holding the lid open


def test_a_lid_nearly_fully_open_is_moved_back_fully_open(lid_and_button, lid_release):
    hinge = lid_release.lid_hinge
    hinge.position = 0.95 * hinge.dof.limits.upper.position

    assert lid_opening_after(
        world=lid_and_button, lid_release=lid_release, steps=50
    ) == pytest.approx(1.0, abs=1e-6)


def test_a_half_open_lid_is_left_where_it_stands(lid_and_button, lid_release):
    hinge = lid_release.lid_hinge
    hinge.position = 0.5 * hinge.dof.limits.upper.position

    assert lid_opening_after(
        world=lid_and_button, lid_release=lid_release, steps=50
    ) == pytest.approx(0.5, abs=1e-3)
