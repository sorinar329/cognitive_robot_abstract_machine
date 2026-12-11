"""
Tests of :class:`~experiments.hsr_robocasa.open_drawer.OpenDrawer`: the drawer it opens
and how its hand takes the drawer's handle.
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

from experiments.hsr_robocasa.open_drawer import OpenDrawer

# %% the kitchen RoboCasa composes for the task


@pytest.fixture(scope="module")
def open_drawer() -> OpenDrawer:
    """
    The task for one seed, with its kitchen composed.
    """
    task = OpenDrawer(seed=0, headless=True)
    task.build_scene()
    return task


@pytest.fixture(scope="module")
def kitchen(open_drawer) -> World:
    """
    The kitchen RoboCasa composed for :func:`open_drawer`.
    """
    return open_drawer.task.world


# %% the drawer


def test_the_drawer_opened_slides_out_of_the_fixture_the_task_refers_to(
    open_drawer, kitchen
):
    drawer = open_drawer.drawer_in(world=kitchen)

    assert drawer.root.parent_kinematic_structure_entity is open_drawer.faced_fixture


# %% the grasp


def test_the_hand_takes_the_handle_inside_its_bar_not_behind_it(open_drawer, kitchen):
    """
    The bar is the handle's part that spans its width; the posts holding it off the
    drawer front leave a gap behind it the fingers must not close in.
    """
    handle = open_drawer.drawer_in(world=kitchen).handle
    shape_boxes = handle.root.collision.bounding_box_collection_in_frame(
        reference_frame=kitchen.root
    ).bounding_boxes
    across = np.abs([-open_drawer.facing[1], open_drawer.facing[0], 0.0])
    bar = max(
        shape_boxes,
        key=lambda box: float(
            np.dot(box.upper.to_np()[:3] - box.lower.to_np()[:3], across)
        ),
    )

    grasp = open_drawer.grasp(handle=handle)

    assert bar.contains(
        point=kitchen.transform(
            spatial_object=grasp.grasp_pose, target_frame=kitchen.root
        ).position
    )
