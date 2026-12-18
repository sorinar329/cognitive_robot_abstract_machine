"""
Tests of :mod:`experiments.hsr_robocasa.simulation_view`: when frames are due, the
camera a viewer asks for, and the frames and video of a running simulation.
"""

from __future__ import annotations

import os
from datetime import timedelta

import imageio.v2 as imageio
import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.geometry import Box, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.observed_simulation import ObservedMujocoSim
from experiments.hsr_robocasa.simulation_view import (
    FrameClock,
    OrbitCamera,
    RobotFollowingVideo,
    SimulationView,
    ViewFile,
)

# %% when frames are due


def test_a_video_gets_one_frame_per_frame_time_reached_however_the_steps_fall():
    clock = FrameClock(frames_per_second=30)
    step_ends = [0.0, 0.01, 0.02, 0.05, 0.3, 0.31, 1.0]

    frame_counts = [clock.frames_due(simulation_time=time) for time in step_ends]

    assert sum(frame_counts) == int(1.0 * 30) + 1
    assert frame_counts[1:3] == [0, 0]


# %% the camera


def test_a_stored_camera_reads_back_equal(tmp_path):
    camera = OrbitCamera(azimuth=10.0, elevation=-60.0, distance=4.0)
    path = tmp_path / ViewFile.CAMERA

    camera.save(path=path)

    assert OrbitCamera.load(path=path) == camera


# %% a viewed simulation


@pytest.fixture
def falling_box_world() -> World:
    """
    A box a metre above the root, free to fall.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        box = Body(name=PrefixedName(name="box"))
        geometry = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        reference_frame=box
                    ),
                    scale=Scale(x=0.1, y=0.1, z=0.1),
                )
            ],
            reference_frame=box,
        )
        box.collision, box.visual = geometry, geometry
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=1.0, reference_frame=root
                ),
            )
        )
    return world


@pytest.mark.skipif(
    "DISPLAY" not in os.environ, reason="off-screen rendering needs a display"
)
def test_a_viewed_simulation_keeps_its_latest_frame_and_a_video_in_simulated_time(
    falling_box_world, tmp_path
):
    view = SimulationView(directory=tmp_path, frames_per_second=30)
    asked_for = OrbitCamera(distance=5.0)
    asked_for.save(path=tmp_path / ViewFile.CAMERA)
    simulation = ObservedMujocoSim(
        observers=[
            RobotFollowingVideo(
                view=view,
                followed_body=falling_box_world.get_body_by_name(name="box"),
            )
        ],
        world=falling_box_world,
        headless=True,
    )
    simulation.start_stepped_simulation()
    for _ in range(20):
        simulation.step_simulation(duration=timedelta(milliseconds=50))
    simulation.stop_simulation()

    assert view.camera == asked_for
    assert (tmp_path / ViewFile.FRAME).exists()
    assert (
        imageio.get_reader(tmp_path / ViewFile.VIDEO).count_frames()
        == int(1.0 * view.frames_per_second) + 1
    )
