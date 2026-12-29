"""
What the HSR's tasks with the lid of the blender share: taking the lid by its knob with
the hand level, which is as high as the HSR's hand reaches.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

import numpy as np

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.blender_pick_place import HSRBlenderPickPlaceTask

# %% the grasp


@dataclass(eq=False, kw_only=True)
class GraspAtPart(GraspCandidate):
    """
    A grasp that takes an object at a part narrower than the object as a whole.
    """

    part_width: float
    """
    How wide the part stands along the axis the fingers close along, in metres.
    """

    @property
    def width_along_closing_axis(self) -> float:
        """
        As :attr:`GraspCandidate.width_along_closing_axis`, of the part alone.
        """
        return self.part_width


# %% the task


@dataclass(kw_only=True)
class HSRBlenderLidTask(HSRBlenderPickPlaceTask, ABC):
    """
    A task that moves the blender's lid, the hand level all along.
    """

    # %% the lid

    @property
    def moved_object(self) -> Body:
        """
        The blender's lid.
        """
        return self.task.world.get_body_by_name(
            name=self.environment.blender.blender_lid.root_body
        )

    @property
    def faced_fixture(self) -> Body:
        """
        The counter the blender stands on.
        """
        return self.counter_under(fixture=self.environment.blender)

    def lid_boxes_in(self, *, world: World) -> list[VolumetricBoundingBox]:
        """
        :return: The boxes around the parts of the lid in the kitchen's frame, from the
            disc that covers the jug up to the knob.
        """
        boxes = self.moved_object.collision.bounding_box_collection_in_frame(
            reference_frame=world.root
        ).bounding_boxes
        return sorted(boxes, key=lambda box: float(box.center.z))

    # %% taking it

    def grasp(self, *, graspable: IsGraspable) -> GraspAtPart:
        """
        :return: The grasp that takes the lid at the middle of its knob, the hand coming
            in level along :attr:`heading`.
        """
        world = graspable.root._world
        knob = self.lid_boxes_in(world=world)[-1]
        world_T_grasp = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=knob.center.x,
            y=knob.center.y,
            z=knob.center.z,
            yaw=self.heading,
            reference_frame=world.root,
        )
        return GraspAtPart(
            graspable=graspable,
            grasp_pose=world.transform(
                spatial_object=world_T_grasp.pose, target_frame=graspable.root
            ),
            part_width=float(
                np.abs(self.leftwards) @ [float(knob.depth), float(knob.width)]
            ),
        )
