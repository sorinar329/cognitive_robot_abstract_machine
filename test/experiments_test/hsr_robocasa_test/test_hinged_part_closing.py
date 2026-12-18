"""
Tests of :class:`~experiments.hsr_robocasa.hinged_part_closing.HSRHingedPartClosingTask`
and the tasks built on it: where the HSR's fingers push a hinged part of an appliance
shut.
"""

from __future__ import annotations

import numpy as np
import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from semantic_digital_twin.world import World

from experiments.hsr_robocasa.close_dishwasher import CloseDishwasher
from experiments.hsr_robocasa.close_electric_kettle_lid import CloseElectricKettleLid
from experiments.hsr_robocasa.close_stand_mixer_head import CloseStandMixerHead
from experiments.hsr_robocasa.hinged_part_closing import (
    HSRHingedPartClosingTask,
    HSRLidClosingTask,
)
from experiments.hsr_robocasa.pressing import HandPlacement

# %% the worlds RoboCasa composes for the tasks, with the HSR at its start


@pytest.fixture(
    scope="module",
    params=[CloseDishwasher, CloseElectricKettleLid, CloseStandMixerHead],
    ids=lambda task_type: task_type.__name__,
)
def closing_task(request) -> HSRHingedPartClosingTask:
    """
    Each task that pushes a hinged part shut, for seed 0.
    """
    return request.param(seed=0, headless=True)


@pytest.fixture(scope="module")
def world(closing_task) -> World:
    """
    The kitchen RoboCasa composed for :func:`closing_task`, with the HSR at its start.
    """
    return closing_task.build_simulated_world()


@pytest.fixture(scope="module")
def placements(closing_task, world) -> list[HandPlacement]:
    """
    Where the hand goes once it reached over the counter.
    """
    return closing_task.hand_placements(
        world=world, fingers=closing_task.closed_fingers_in(world=world)
    )


def leading_side_beyond_point(
    *,
    task: HSRHingedPartClosingTask,
    world: World,
    placement: HandPlacement,
    point: np.ndarray,
    direction: np.ndarray,
) -> float:
    """
    :return: How far the fingers' side that leads along ``direction`` is beyond
        ``point``, along ``direction``, with the hand at ``placement``.
    """
    fingers = task.closed_fingers_in(world=world)
    leading_side = placement.position + (
        task.leading_extent(fingers=fingers, direction=direction) * direction
    )
    return float(np.dot(leading_side - point, direction))


# %% pushing a hinged part shut


def test_robocasa_does_not_count_the_part_closed_at_the_start(closing_task, world):
    assert not closing_task.is_successful(world=world)


def test_the_fingers_come_in_before_the_pushed_point_without_touching_the_part(
    closing_task, world, placements
):
    opening = closing_task.hinge_in(world=world).position

    assert not placements[0].touches_the_appliance
    assert leading_side_beyond_point(
        task=closing_task,
        world=world,
        placement=placements[0],
        point=closing_task.pushed_point_at(opening=opening, world=world),
        direction=closing_task.closing_direction_at(opening=opening, world=world),
    ) == pytest.approx(-closing_task.approach_distance)


def test_the_fingers_end_past_where_the_pushed_point_rests_once_shut(
    closing_task, world, placements
):
    shut = closing_task.hinge_in(world=world).dof.limits.lower.position

    assert placements[-1].touches_the_appliance
    assert leading_side_beyond_point(
        task=closing_task,
        world=world,
        placement=placements[-1],
        point=closing_task.pushed_point_at(opening=shut, world=world),
        direction=closing_task.closing_direction_at(opening=shut, world=world),
    ) == pytest.approx(closing_task.closing_depth)


def test_the_fingers_push_the_part_at_every_step_of_its_arc(closing_task, placements):
    assert len(placements) == closing_task.push_steps + 1
    assert all(placement.touches_the_appliance for placement in placements[1:])


# %% where the part is pushed


def test_the_dishwasher_door_is_pushed_below_its_upper_edge():
    task = CloseDishwasher(seed=0, headless=True)
    world = task.build_simulated_world()
    hinge = task.hinge_in(world=world)
    with world.reset_state_context():
        hinge.position = hinge.dof.limits.lower.position
        door_top = (
            hinge.child.collision.bounding_box_collection_in_frame(
                reference_frame=world.root
            )
            .bounding_box()
            .max_z
        )

    assert task.pushed_point_when_closed(world=world)[2] == pytest.approx(
        door_top - task.push_below_the_top
    )


def test_a_lid_is_pushed_on_its_upper_face_part_of_the_way_to_its_free_edge():
    task: HSRLidClosingTask = CloseElectricKettleLid(seed=0, headless=True)
    world = task.build_simulated_world()
    hinge = task.hinge_in(world=world)
    with world.reset_state_context():
        hinge.position = hinge.dof.limits.lower.position
        closed = hinge.child.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_box()
    pushed = task.pushed_point_when_closed(world=world)
    lower = np.array([closed.min_x, closed.min_y])
    upper = np.array([closed.max_x, closed.max_y])
    along = int(np.argmax(np.abs(pushed[:2] - (lower + upper) / 2)))
    ends = []
    for end in (lower[along], upper[along]):
        point = pushed.copy()
        point[along] = end
        moved = task.point_on_part_at(
            point=point, opening=hinge.dof.limits.upper.position, world=world
        )
        ends.append((float(np.linalg.norm(moved - point)), end))
    [(_, hinge_end), (_, free_end)] = sorted(ends)

    assert pushed[2] == pytest.approx(closed.max_z)
    assert (pushed[along] - hinge_end) / (free_end - hinge_end) == pytest.approx(
        task.pushed_fraction
    )
