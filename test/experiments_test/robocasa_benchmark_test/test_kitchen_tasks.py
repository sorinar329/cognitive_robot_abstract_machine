"""
Tests of the catalogue of RoboCasa365 kitchen tasks and of matching its tasks to robots.
"""

from __future__ import annotations

import pytest

from experiments.robocasa_benchmark.capabilities import Capability
from experiments.robocasa_benchmark.capability_labels import CapabilityLabels
from experiments.robocasa_benchmark.exceptions import MissingCapabilityLabelError
from experiments.robocasa_benchmark.kitchen_tasks import (
    KitchenTask,
    KitchenTaskCatalogue,
    TaskKind,
)
from experiments.robocasa_benchmark.robots import HSRRoboCasaRobot

# %% matching tasks to robots


def test_a_task_is_performable_by_a_robot_with_every_capability_it_requires():
    task = KitchenTask(
        name="OpenCabinet",
        kind=TaskKind.ATOMIC,
        required_capabilities=(
            Capability.OPENING_AND_CLOSING_DOORS,
            Capability.MOBILITY,
        ),
    )

    assert task.is_performable_by(robot=HSRRoboCasaRobot())


def test_a_task_reaching_a_wall_mounted_fixture_is_not_performable_by_the_hsr():
    task = KitchenTask(
        name="PickPlaceCounterToCabinet",
        kind=TaskKind.ATOMIC,
        required_capabilities=(
            Capability.PICK_AND_PLACE,
            Capability.REACHING_WALL_MOUNTED_FIXTURES,
        ),
    )

    assert not task.is_performable_by(robot=HSRRoboCasaRobot())


def test_the_catalogue_selects_the_tasks_a_robot_can_perform():
    drawer_task = KitchenTask(
        name="OpenDrawer",
        kind=TaskKind.ATOMIC,
        required_capabilities=(Capability.OPENING_AND_CLOSING_DRAWERS,),
    )
    upper_cabinet_task = KitchenTask(
        name="OpenCabinet",
        kind=TaskKind.ATOMIC,
        required_capabilities=(
            Capability.OPENING_AND_CLOSING_DOORS,
            Capability.REACHING_WALL_MOUNTED_FIXTURES,
        ),
    )
    catalogue = KitchenTaskCatalogue(tasks=[drawer_task, upper_cabinet_task])

    assert catalogue.tasks_performable_by(robot=HSRRoboCasaRobot()) == [drawer_task]


# %% the stored catalogue


@pytest.fixture(scope="module")
def catalogue() -> KitchenTaskCatalogue:
    """
    The catalogue as stored in the repository.
    """
    return KitchenTaskCatalogue.load()


def test_the_stored_catalogue_names_every_task_once(catalogue):
    names = [task.name for task in catalogue.tasks]

    assert len(names) == len(set(names))


def test_the_stored_catalogue_lists_its_tasks_by_name(catalogue):
    names = [task.name for task in catalogue.tasks]

    assert names == sorted(names)


def test_the_stored_catalogue_lists_required_capabilities_in_declaration_order(
    catalogue,
):
    declaration_order = list(Capability)

    for task in catalogue.tasks:
        assert list(task.required_capabilities) == sorted(
            task.required_capabilities, key=declaration_order.index
        )


def test_every_subtask_in_the_stored_catalogue_is_labelled(catalogue):
    labels = CapabilityLabels.load()

    for task in catalogue.tasks:
        for subtask in task.subtasks:
            assert subtask in labels.capabilities_by_name


# %% labels


def test_an_unlabelled_subtask_raises():
    labels = CapabilityLabels(capabilities_by_name={})

    with pytest.raises(MissingCapabilityLabelError):
        labels.labelled_capabilities(name="OpenCabinet")


def test_a_composite_task_requires_its_own_label_and_its_subtasks_labels():
    labels = CapabilityLabels(
        capabilities_by_name={
            "PrepareCoffee": frozenset({Capability.REACHING_WALL_MOUNTED_FIXTURES}),
            "CoffeeSetupMug": frozenset({Capability.PICK_AND_PLACE}),
            "StartCoffeeMachine": frozenset({Capability.PRESSING_BUTTONS}),
        }
    )

    capabilities = labels.required_capabilities(
        task_name="PrepareCoffee", subtasks=("CoffeeSetupMug", "StartCoffeeMachine")
    )

    assert capabilities == {
        Capability.REACHING_WALL_MOUNTED_FIXTURES,
        Capability.PICK_AND_PLACE,
        Capability.PRESSING_BUTTONS,
    }


def test_a_composite_task_needs_no_label_of_its_own_when_it_has_subtasks():
    labels = CapabilityLabels(
        capabilities_by_name={
            "OpenDrawer": frozenset({Capability.OPENING_AND_CLOSING_DRAWERS})
        }
    )

    capabilities = labels.required_capabilities(
        task_name="ReachForUtensils", subtasks=("OpenDrawer",)
    )

    assert capabilities == {Capability.OPENING_AND_CLOSING_DRAWERS}


def test_a_task_without_subtasks_has_to_be_labelled_itself():
    labels = CapabilityLabels(capabilities_by_name={})

    with pytest.raises(MissingCapabilityLabelError):
        labels.required_capabilities(task_name="PanTransfer", subtasks=())
