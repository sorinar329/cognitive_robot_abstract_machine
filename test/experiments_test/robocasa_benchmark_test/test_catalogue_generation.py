"""
Tests of generating the catalogue of RoboCasa365 kitchen tasks from RoboCasa.
"""

from __future__ import annotations

import pytest

from semantic_digital_twin.adapters.robocasa_dataset.mujoco_compat import (
    robocasa_version_assertions_relaxed,
)

with robocasa_version_assertions_relaxed():
    pytest.importorskip("robocasa", reason="robocasa is not installed")

from experiments.robocasa_benchmark.catalogue_generation import (
    KitchenTaskCatalogueGenerator,
)
from experiments.robocasa_benchmark.kitchen_tasks import KitchenTaskCatalogue

# %% the catalogue built from RoboCasa


def test_the_stored_catalogue_matches_what_robocasa_and_the_labels_give():
    assert KitchenTaskCatalogueGenerator().generate() == KitchenTaskCatalogue.load()


def test_a_subtask_constant_without_the_subtask_prefix_is_read():
    subtasks = KitchenTaskCatalogueGenerator().labelled_subtasks(task_name="CleanBoard")

    assert "PickPlaceCabinetToCounter" in subtasks
