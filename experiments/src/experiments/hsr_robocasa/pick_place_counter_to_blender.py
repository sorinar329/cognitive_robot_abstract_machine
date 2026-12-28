"""
RoboCasa's PickPlaceCounterToBlender, performed by the HSR in MuJoCo: pick the fruit
from the counter and drop it into the open jug of the blender.

Run it with::

    python -m experiments.hsr_robocasa.pick_place_counter_to_blender [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from cramph.node import StatechartNode
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactStiffness
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceTask

# %% the task


@dataclass(kw_only=True)
class PickPlaceCounterToBlender(HSRPickPlaceTask):
    """
    Pick the fruit from the counter and drop it into the blender's jug: the HSR takes it
    with the hand pointing steeply down and turns it by a quarter before letting it go,
    which stands a long fruit upright over the jug.
    """

    grasp_pitch: float = np.deg2rad(75)
    """
    As :attr:`HSRPickPlaceTask.grasp_pitch`, less steep than straight down so that the
    hand points upwards once the fruit is turned by a quarter, which lifts the fruit
    higher than the HSR's wrist reaches.
    """

    release_clearance: float = 0.04
    """
    How far above the rim of the jug the fingers let the fruit go, in metres: high
    enough that they open and draw back above it, while a long fruit already reaches
    into the jug.
    """

    carrying_clearance: float = 0.02
    """
    How far above the rim of the jug the fruit's lowest point is carried, in metres.
    """

    fingertip_stiffness: ContactStiffness = field(
        default_factory=lambda: ContactStiffness(
            time_constant=timedelta(milliseconds=2)
        )
    )
    """
    As :attr:`HSRPickPlaceTask.fingertip_stiffness`, stiff enough that the fingertips do
    not sink into a fruit of a few grams, which would stay stuck to one of them.
    """

    open_hand_reach: float = 0.1
    """
    How far the HSR's open hand reaches to either side of its middle, in metres.
    """

    # %% taking the fruit beside the blender

    def blender_in(self, *, world: World) -> Body:
        """
        :return: The root body of the blender.
        """
        return world.get_body_by_name(
            name=f"{self.environment.blender.naming_prefix}main"
        )

    @property
    def leftwards(self) -> np.ndarray:
        """
        The unit vector to the left of :attr:`facing`, in the kitchen's floor plane.
        """
        return np.array([-self.facing[1], self.facing[0]])

    def grasp(self, *, graspable: IsGraspable) -> GraspCandidate:
        """
        As :meth:`HSRPickPlaceTask.grasp`, moved sideways just as far from the blender
        as the open hand needs to come down beside it.
        """
        world = graspable.root._world
        world_T_middle = super().grasp(graspable=graspable).world_T_grasp
        blender = self.extent(body=self.blender_in(world=world))
        blender_half_width = float(
            np.abs(self.leftwards) @ [float(blender.depth), float(blender.width)] / 2
        )
        from_blender = float(
            (world_T_middle.position.to_np()[:2] - blender.center.to_np()[:2])
            @ self.leftwards
        )
        missing_room = max(
            0.0, blender_half_width + self.open_hand_reach - abs(from_blender)
        )
        x, y = np.sign(from_blender) * missing_room * self.leftwards
        world_T_grasp = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, reference_frame=world.root
            )
            @ world_T_middle.to_coordinate_change()
        ).pose
        return GraspCandidate(
            graspable=graspable,
            grasp_pose=world.transform(
                spatial_object=world_T_grasp, target_frame=graspable.root
            ),
        )

    # %% where the fruit is let go

    def jug_in(self, *, world: World) -> Body:
        """
        :return: The wall of the blender's jug, open at its top.
        """
        return world.get_body_by_name(
            name=f"{self.environment.blender.naming_prefix}pitcher"
        )

    def release_grasp_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: The grasp frame when the fruit is let go: the fruit upright over the
            middle of the jug, the hand :attr:`release_clearance` above the rim.
        """
        jug = self.extent(body=self.jug_in(world=world))
        return self.upright_grasp_pose(
            x=float(jug.center.x),
            y=float(jug.center.y),
            z=float(jug.max_z) + self.release_clearance,
            world=world,
        )

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Where :meth:`release_grasp_pose` holds the fruit.
        """
        return self.held_object_pose(
            grasp_pose=self.release_grasp_pose(world=world), world=world
        )

    def upright_grasp_pose(
        self, *, x: float, y: float, z: float, world: World
    ) -> Pose3Dimensional:
        """
        :return: The grasp frame at that place in the kitchen's frame that holds the
            fruit turned by a quarter from how it was taken, its far end up.
        """
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x,
            y=y,
            z=z,
            pitch=self.grasp_pitch - np.pi / 2,
            yaw=self.heading,
            reference_frame=world.root,
        ).pose

    def held_object_pose(
        self, *, grasp_pose: Pose3Dimensional, world: World
    ) -> Pose3Dimensional:
        """
        :param grasp_pose: The grasp frame of the hand holding the fruit.
        :param world: The world holding the fruit.
        :return: Where the fruit is, in the kitchen's frame, held at its middle, where
            the closing fingers bring it.
        """
        fruit_T_grasp = (
            super()
            .grasp(graspable=self.graspable_in(world=world))
            .grasp_pose.to_coordinate_change()
        )
        return (grasp_pose.to_coordinate_change() @ fruit_T_grasp.inverse()).pose

    def held_depth_below_grasp(self, *, world: World) -> float:
        """
        :param world: The world holding the fruit.
        :return: How far the bounding box of the fruit reaches below the point the
            hand holds it at once it is upright, in metres.
        """
        world_T_fruit = self.held_object_pose(
            grasp_pose=self.upright_grasp_pose(x=0.0, y=0.0, z=0.0, world=world),
            world=world,
        ).to_np()
        box = self.moved_object.collision.bounding_box_collection_in_frame(
            reference_frame=self.moved_object
        ).bounding_box()
        up_in_fruit = world_T_fruit[2, :3]
        lowest = np.where(
            up_in_fruit > 0,
            [box.min_x, box.min_y, box.min_z],
            [box.max_x, box.max_y, box.max_z],
        ).astype(float)
        return -float(up_in_fruit @ lowest + world_T_fruit[2, 3])

    # %% carrying the fruit

    def carrying_grasp_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: The grasp frame in which the fruit is carried past the blender: as in
            :meth:`release_grasp_pose`, but in front of where the fruit was taken and
            :meth:`release_descent` higher.
        """
        release = self.release_grasp_pose(world=world).position.to_np()[:3]
        fruit = self.moved_object.global_pose.position.to_np()[:2]
        x, y = release[:2] + ((fruit - release[:2]) @ self.leftwards) * self.leftwards
        return self.upright_grasp_pose(
            x=x,
            y=y,
            z=float(release[2]) + self.release_descent(world=world),
            world=world,
        )

    def release_descent(self, *, world: World) -> float:
        """
        As :meth:`HSRPickPlaceTask.release_descent`: from where the fruit's lowest point
        is :attr:`carrying_clearance` above the rim of the jug.
        """
        return max(
            0.0,
            self.held_depth_below_grasp(world=world)
            + self.carrying_clearance
            - self.release_clearance,
        )

    def steps_before_carrying(self, *, arm: Arm, world: World) -> list[StatechartNode]:
        """
        As :meth:`HSRPickPlaceTask.steps_before_carrying`: raise the fruit above the rim
        of the jug the HSR drives to.
        """
        return [
            MoveManipulatorAction(
                arm=arm,
                goal_pose=arm.end_effector.tool_frame_goal_for_grasp(
                    grasp_pose=self.carrying_grasp_pose(world=world)
                ),
            )
        ]


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = PickPlaceCounterToBlender(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"PickPlaceCounterToBlender, seed {seed}: "
        f"{'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
