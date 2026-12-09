"""
RoboCasa's PickPlaceCounterToSink, performed by the HSR in MuJoCo: pick the object from
the counter and place it in the sink.

Run it with::

    python -m experiments.hsr_robocasa.pick_place_counter_to_sink [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from coraplex.plans.context_extensions import RobotAccess
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import MoveTorsoAction, ParkArmsAction
from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.statechart import Statechart
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.robocasa_task import FixtureReference, HSRRoboCasaTask

# %% the task


@dataclass(kw_only=True)
class PickPlaceCounterToSink(HSRRoboCasaTask):
    """
    Pick the object from the counter and place it in the sink: the HSR stands at the
    counter in front of the object, takes it with its hand pitched down, stands in front
    of the sink and sets the object down on the near half of the sink's widest basin.
    """

    grasp_pitch: float = np.pi / 4
    """
    How steeply the hand comes down onto the object, in radians below the horizontal.
    """

    release_clearance: float = 0.1
    """
    How far above the basin's floor the HSR lets the object go, in metres: high enough
    that the hand, pitched by :attr:`grasp_pitch`, stays above the basin's front wall.
    """

    @property
    def sink(self) -> Body:
        """
        The sink the object is set down in.
        """
        return self.task.referenced_fixtures[FixtureReference.SINK]

    def build_statechart(self, *, context: StatechartContext) -> Statechart:
        """
        Raise the torso, park the arm, take the object from the counter, carry it to the
        sink and set it down there.
        """
        world = context.world
        robot = context.require_extension(extension_type=RobotAccess).robot
        [arm] = robot.all_arms
        graspable = self.graspable_in(world=world)
        object_pose = self.moved_object.global_pose
        goal_pose = self.goal_pose(world=world)
        statechart = Statechart(context=context)
        statechart.add_node(
            node=Sequence(
                nodes=[
                    MoveTorsoAction(torso_state=TorsoState.HIGH),
                    ParkArmsAction(arms=robot.all_arms),
                    NavigateAction(
                        planar_goal_pose=self.standing_pose_facing(
                            point=object_pose.position, world=world
                        )
                    ),
                    PickUpAction(
                        grasp_candidate=self.grasp(graspable=graspable), arm=arm
                    ),
                    NavigateAction(
                        planar_goal_pose=self.standing_pose_facing(
                            point=goal_pose.position, world=world
                        )
                    ),
                    PlaceAction(arm=arm, graspable=graspable, goal_pose=goal_pose),
                    ParkArmsAction(arms=robot.all_arms),
                ]
            )
        )
        return statechart

    def graspable_in(self, *, world: World) -> IsGraspable:
        """
        :return: The annotation of the object to move.
        """
        [graspable] = [
            annotation
            for annotation in world.get_semantic_annotations_by_type(
                semantic_annotation_type=IsGraspable
            )
            if annotation.root is self.moved_object
        ]
        return graspable

    def grasp(self, *, graspable: IsGraspable) -> GraspCandidate:
        """
        :return: The grasp that takes the object at its middle, the hand coming in along
            :attr:`heading` and pitched :attr:`grasp_pitch` down, the fingers closing
            across the heading.
        """
        world = graspable.root._world
        middle = self.extent(body=graspable.root).center
        world_T_grasp = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=middle.x,
            y=middle.y,
            z=middle.z,
            pitch=self.grasp_pitch,
            yaw=self.heading,
            reference_frame=world.root,
        )
        return GraspCandidate(
            graspable=graspable,
            grasp_pose=world.transform(
                spatial_object=world_T_grasp.pose, target_frame=graspable.root
            ),
        )

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Where the object is let go: over the middle of the near half of the
            sink's widest basin, :attr:`release_clearance` above its floor, turned as it
            stands on the counter.
        """
        floor = self.basin_floor()
        facing = np.array([np.cos(self.heading), np.sin(self.heading)])
        depth = abs(float(np.dot([floor.depth, floor.width], np.abs(facing))))
        x, y = (
            np.array([float(floor.center.x), float(floor.center.y)])
            - (depth / 4) * facing
        )
        object_box = self.moved_object.collision.bounding_box_collection_in_frame(
            reference_frame=self.moved_object
        ).bounding_box()
        return Pose3Dimensional(
            position=Point3Dimensional(
                x=x,
                y=y,
                z=floor.max_z - object_box.min_z + self.release_clearance,
                reference_frame=world.root,
            ),
            orientation=self.moved_object.global_pose.quaternion,
            reference_frame=world.root,
        )

    def basin_floor(self) -> VolumetricBoundingBox:
        """
        :return: The floor of the sink's widest basin, in the kitchen's frame: the
            widest of the sink's collision boxes that lies flat.
        """
        world = self.sink._world
        boxes = self.sink.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_boxes
        return max(
            (box for box in boxes if box.height < min(box.width, box.depth)),
            key=lambda box: box.width * box.depth,
        )

    @staticmethod
    def extent(*, body: Body) -> VolumetricBoundingBox:
        """
        :return: The axis-aligned box the collision geometry of ``body`` occupies in its
            world's frame.
        """
        return body.collision.bounding_box_collection_in_frame(
            reference_frame=body._world.root
        ).bounding_box()


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = PickPlaceCounterToSink(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"PickPlaceCounterToSink, seed {seed}: {'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
