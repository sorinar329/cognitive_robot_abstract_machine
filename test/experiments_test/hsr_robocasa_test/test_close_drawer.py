"""
Tests of :class:`~experiments.hsr_robocasa.close_drawer.CloseDrawer`: the drawer it
closes, open at the start, and where the HSR starts beside it.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from semantic_digital_twin.world import World

from experiments.hsr_robocasa.close_drawer import CloseDrawer

# %% the world RoboCasa composes for the task, with the HSR at its start


@pytest.fixture(scope="module")
def close_drawer() -> CloseDrawer:
    """
    The task for the seed whose RoboCasa start stands against the open drawer.
    """
    return CloseDrawer(seed=1, headless=True)


@pytest.fixture(scope="module")
def world(close_drawer) -> World:
    """
    The kitchen RoboCasa composed for :func:`close_drawer`, with the HSR at its start.
    """
    return close_drawer.build_simulated_world()


# %% the drawer


def test_robocasa_does_not_count_the_drawer_closed_at_the_start(close_drawer, world):
    assert not close_drawer.is_successful(world=world)


def test_the_hsr_faces_the_front_of_the_open_drawer_not_of_its_case(
    close_drawer, world
):
    drawer = close_drawer.drawer_in(world=world)

    assert close_drawer.faced_fixture is drawer.root


# %% where the HSR starts


def test_the_hsr_starts_with_its_base_clear_of_the_open_drawer(close_drawer, world):
    base = close_drawer.robot_in(world=world).mobile_base.root
    base_front = close_drawer.extent_along_heading(body=base, world=world).farthest
    drawer_front = close_drawer.extent_along_heading(
        body=close_drawer.faced_fixture, world=world
    ).nearest

    assert base_front <= drawer_front - close_drawer.base_clearance + 1e-6
