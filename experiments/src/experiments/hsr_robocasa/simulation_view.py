"""
The running MuJoCo simulation of a task, rendered off-screen from a camera orbiting the
robot: the latest frame for a live view, and every frame into the run's video, which
plays in simulated time however fast the run computed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import timedelta
from enum import StrEnum
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from krrood.adapters.json_serializer import from_json, to_json
from typing_extensions import Any, Self

from physics_simulators.mujoco_simulator import MujocoSimulator
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.mujoco_video_recording import VideoResolution
from semantic_digital_twin.world_description.world_entity import Body

# %% files


class ViewFile(StrEnum):
    """
    The files a :class:`SimulationView` keeps in its folder.
    """

    FRAME = "frame.jpg"
    """
    The latest frame, replaced as each new one is rendered.
    """

    CAMERA = "camera.json"
    """
    The :class:`OrbitCamera` a viewer asks for; read again whenever it changes.
    """

    VIDEO = "video.mp4"
    """
    Every frame of the run, encoded as H.264 so browsers play it.
    """


# %% the camera


@dataclass(kw_only=True)
class OrbitCamera:
    """
    A camera looking at a point above the robot from a direction and distance a viewer
    turns and zooms.
    """

    azimuth: float = 135.0
    """
    The direction the camera looks from, in degrees around the vertical, counted from
    the world's x axis.
    """

    elevation: float = -25.0
    """
    How far the camera looks down, in degrees; negative is from above.
    """

    distance: float = 2.5
    """
    How far the camera stands from the point it looks at, in metres.
    """

    lookat_height: float = 0.7
    """
    How far above the robot's root the camera looks, in metres.
    """

    def to_mujoco(self, *, robot_position: np.ndarray) -> mujoco.MjvCamera:
        """
        :param robot_position: Where the robot's root is, in the world's frame.
        :return: MuJoCo's free camera with this view.
        """
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = robot_position + np.array([0.0, 0.0, self.lookat_height])
        camera.azimuth = self.azimuth
        camera.elevation = self.elevation
        camera.distance = self.distance
        return camera

    @classmethod
    def load(cls, *, path: Path) -> Self:
        """
        :param path: A file :meth:`save` wrote.
        :return: The camera stored there.
        """
        return from_json(json.loads(path.read_text()))

    def save(self, *, path: Path) -> None:
        """
        Store the camera in ``path``, so that a reader never sees it half written.

        :param path: The file to store it in.
        """
        draft = path.with_name(f".{path.name}")
        draft.write_text(json.dumps(to_json(self)))
        draft.replace(path)


# %% when frames are taken


@dataclass(kw_only=True)
class FrameClock:
    """
    Tells how many frames a video of a fixed frame rate needs as simulated time moves
    on, so that the video plays in simulated time.
    """

    frames_per_second: int
    """
    The video's frame rate.
    """

    next_frame_time: float = 0.0
    """
    The simulated time, in seconds, the next frame belongs to.
    """

    def frames_due(self, *, simulation_time: float) -> int:
        """
        Count the frames whose time has come by ``simulation_time``, and move on past
        them.

        :param simulation_time: The simulated time reached, in seconds.
        :return: How many frames the video needs now, each showing the state reached.
        """
        if simulation_time < self.next_frame_time:
            return 0
        count = (
            int((simulation_time - self.next_frame_time) * self.frames_per_second) + 1
        )
        self.next_frame_time += count / self.frames_per_second
        return count


# %% the view


@dataclass(kw_only=True)
class SimulationView:
    """
    Renders a running simulation into :attr:`directory`: the latest frame and the video
    of the whole run, from the :class:`OrbitCamera` a viewer last asked for.
    """

    directory: Path
    """
    The folder the frame, the camera and the video are kept in.
    """

    frames_per_second: int = 30
    """
    How many frames the video has per simulated second.
    """

    resolution: VideoResolution = field(
        default_factory=lambda: VideoResolution(width=640, height=480)
    )
    """
    The size of the frames.
    """

    camera: OrbitCamera = field(default_factory=OrbitCamera)
    """
    The camera the frames are rendered from, until a viewer asks for another one.
    """

    clock: FrameClock = field(init=False)
    """
    Tells when the next frames are due.
    """

    renderer: mujoco.Renderer | None = field(init=False, default=None)
    """
    Renders the frames, made with the first frame, in the thread that steps the
    simulation.
    """

    video_writer: Any = field(init=False, default=None)
    """
    Encodes the frames into :attr:`ViewFile.VIDEO`, opened with the first frame.
    """

    camera_file_time: float | None = field(init=False, default=None)
    """
    When the camera file was last changed as last read, or ``None`` if it was never
    read.
    """

    def __post_init__(self) -> None:
        self.clock = FrameClock(frames_per_second=self.frames_per_second)

    def capture(
        self, *, simulator: MujocoSimulator, robot_position: np.ndarray
    ) -> None:
        """
        Render the frames due by the simulator's time, if any, and keep them.

        :param simulator: The simulator that steps the simulation.
        :param robot_position: Where the robot's root is, in the world's frame.
        """
        count = self.clock.frames_due(simulation_time=simulator.current_simulation_time)
        if count == 0:
            return
        self.read_camera()
        with simulator._model_lock:
            if self.renderer is None:
                self.renderer = mujoco.Renderer(
                    simulator._mj_model,
                    self.resolution.height,
                    self.resolution.width,
                )
            self.renderer.update_scene(
                simulator._mj_data,
                camera=self.camera.to_mujoco(robot_position=robot_position),
            )
            frame = self.renderer.render()
        self.keep_frame(frame=frame, count=count)

    def read_camera(self) -> None:
        """
        Take the camera a viewer stored in :attr:`ViewFile.CAMERA`, if it changed.
        """
        path = self.directory / ViewFile.CAMERA
        if not path.exists() or path.stat().st_mtime == self.camera_file_time:
            return
        self.camera_file_time = path.stat().st_mtime
        self.camera = OrbitCamera.load(path=path)

    def keep_frame(self, *, frame: np.ndarray, count: int) -> None:
        """
        Make ``frame`` the latest frame, and add it to the video ``count`` times.

        :param frame: The rendered frame.
        :param count: How many frames of the video it fills.
        """
        draft = self.directory / f".{ViewFile.FRAME}"
        imageio.imwrite(draft, frame, format="jpeg")
        draft.replace(self.directory / ViewFile.FRAME)
        if self.video_writer is None:
            self.video_writer = imageio.get_writer(
                self.directory / ViewFile.VIDEO,
                fps=self.frames_per_second,
                codec="libx264",
            )
        for _ in range(count):
            self.video_writer.append_data(frame)

    def close(self) -> None:
        """
        Finish the video and release the renderer.
        """
        if self.video_writer is not None:
            self.video_writer.close()
        if self.renderer is not None:
            self.renderer.close()


# %% the simulation it renders


class ViewedMujocoSim(MujocoSim):
    """
    A MuJoCo simulation whose :class:`SimulationView` is rendered after every step.
    """

    view: SimulationView
    """
    The view rendered after every step.
    """

    followed_body: Body
    """
    The body the view's camera looks at: the robot's root.
    """

    def __init__(
        self, *, view: SimulationView, followed_body: Body, **keyword_arguments: Any
    ) -> None:
        """
        :param view: The view rendered after every step.
        :param followed_body: The body the view's camera looks at.
        :param keyword_arguments: As :class:`MujocoSim` takes them.
        """
        super().__init__(**keyword_arguments)
        self.view = view
        self.followed_body = followed_body

    def step_simulation(self, *, duration: timedelta) -> None:
        """
        As :meth:`MujocoSim.step_simulation`, then render the frames due.
        """
        super().step_simulation(duration=duration)
        self.view.capture(
            simulator=self.simulator,
            robot_position=self.followed_body.global_pose.position.to_np()[:3],
        )

    def stop_simulation(self) -> None:
        """
        As :meth:`MujocoSim.stop_simulation`, then finish the video.
        """
        super().stop_simulation()
        self.view.close()
