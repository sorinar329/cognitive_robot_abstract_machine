"""
RoboCasa's PackDessert, performed by the HSR in MuJoCo: pick the dessert from the
counter and put it into the open box that contains the cooked food.

Run it with::

    python -m experiments.hsr_robocasa.pack_dessert [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np

from krrood_spatial_math.spatial_types import Point3Dimensional, Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactStiffness
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceTask
from experiments.hsr_robocasa.robocasa_task import TaskObject

# %% the task


@dataclass(kw_only=True)
class PackDessert(HSRPickPlaceTask):
    """
    Pick the dessert from the counter and drop it into the open box, beside the cooked
    food that is in it.
    """

    grasp_pitch: float = np.pi / 3
    """
    As :attr:`HSRPickPlaceTask.grasp_pitch`, steep enough that the fingers close around
    the middle of a flat dessert rather than its near edge, which slips out of them.
    """

    release_clearance: float = 0.0
    """
    As :attr:`HSRPickPlaceTask.release_clearance`, above the rim of the box: as low as
    the dessert passes over it, since the hand still has to draw back upwards.
    """

    carrying_clearance: float = 0.02
    """
    How far above the box and the cooked food in it the dessert's lowest point is
    carried, in metres.
    """

    lowest_grasp_height: float = 0.025
    """
    How far above the counter the HSR takes the dessert at least, in metres, so that the
    fingertips of the pitched hand stay off the counter.
    """

    fingertip_stiffness: ContactStiffness = field(
        default_factory=lambda: ContactStiffness(
            time_constant=timedelta(milliseconds=2)
        )
    )
    """
    As :attr:`HSRPickPlaceTask.fingertip_stiffness`, stiff enough that the fingertips do
    not sink into a dessert of a few grams, which would stay stuck to one of them.
    """

    # %% what is on the counter

    @property
    def moved_object(self) -> Body:
        """
        The dessert.
        """
        return self.task_object(role=TaskObject.DESSERT)

    @property
    def container(self) -> Body:
        """
        The open box the dessert is put into.
        """
        return self.task_object(role=TaskObject.COOKED_FOOD_CONTAINER)

    @property
    def cooked_food(self) -> Body:
        """
        The food that is in the box already.
        """
        return self.task_object(role=TaskObject.COOKED_FOOD)

    def container_box(self) -> VolumetricBoundingBox:
        """
        :return: The bounding box of :attr:`container`, in its own frame.
        """
        return self.container.collision.bounding_box_collection_in_frame(
            reference_frame=self.container
        ).bounding_box()

    def cooked_food_box(self) -> VolumetricBoundingBox:
        """
        :return: The bounding box of :attr:`cooked_food`, in the frame of
            :attr:`container`.
        """
        return self.cooked_food.collision.bounding_box_collection_in_frame(
            reference_frame=self.container
        ).bounding_box()

    def boxes_beside_object(self, *, world: World) -> list[VolumetricBoundingBox]:
        """
        :return: The box around :attr:`container`, next to which the dessert lies.
        """
        return [self.extent(body=self.container)]

    # %% taking the dessert

    def centred_grasp(self, *, graspable: IsGraspable) -> GraspCandidate:
        """
        As :meth:`HSRPickPlaceTask.centred_grasp`, above the dessert's middle where that
        is lower than :attr:`lowest_grasp_height`.
        """
        grasp = super().centred_grasp(graspable=graspable)
        height = float(grasp.world_T_grasp.position.z) - self.counter_height
        return self.moved_grasp(
            grasp=grasp, z=max(0.0, self.lowest_grasp_height - height)
        )

    def lift_distance(self) -> float:
        """
        :return: How far the HSR lifts the dessert: just far enough to carry it over the
            box, since the stretched arm pulls the base towards the counter as it rises.
        """
        highest_in_way = max(
            float(self.extent(body=body).max_z)
            for body in (self.container, self.cooked_food)
        )
        lowest = float(self.extent(body=self.moved_object).min_z)
        return highest_in_way + self.carrying_clearance - lowest

    # %% where the HSR stands

    def standing_pose_facing(
        self, *, point: Point3Dimensional, world: World
    ) -> Pose2Dimensional:
        """
        As :meth:`HSRRoboCasaTask.standing_pose_facing`, moved back where the fridge
        beside the counter, which stands out further, is in the way.
        """
        return self.standing_pose_clear_of_furniture(
            pose=super().standing_pose_facing(point=point, world=world), world=world
        )

    # %% where the dessert is let go

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Above the rim of :attr:`container`, over
            :meth:`free_place_in_container`.
        """
        free_place = world.transform(
            spatial_object=self.free_place_in_container(), target_frame=world.root
        )
        return self.release_pose(
            x=float(free_place.x),
            y=float(free_place.y),
            support_height=self.extent(body=self.container).max_z,
            world=world,
        )

    def release_descent(self, *, world: World) -> float:
        """
        :return: How far the dessert is lowered to :meth:`goal_pose` from the height it is
            carried at, so that the arm does not raise it any further over the box.
        """
        carried_height = self.moved_object.global_pose.position.z + self.lift_distance()
        return max(0.0, float(carried_height - self.goal_pose(world=world).position.z))

    def free_place_in_container(self) -> Point3Dimensional:
        """
        :return: The middle of the wider of the two places the cooked food leaves free
            along the longer side of :attr:`container`, in the container's frame.
        """
        container = self.container_box()
        cooked_food = self.cooked_food_box()
        container_low = np.array([container.min_x, container.min_y], dtype=float)
        container_high = np.array([container.max_x, container.max_y], dtype=float)
        food_low = np.array([cooked_food.min_x, cooked_food.min_y], dtype=float)
        food_high = np.array([cooked_food.max_x, cooked_food.max_y], dtype=float)
        longer_side = int(np.argmax(container_high - container_low))
        middle_before_food = (container_low + food_low) / 2
        middle_after_food = (food_high + container_high) / 2
        is_wider_before_food = (food_low - container_low)[longer_side] > (
            container_high - food_high
        )[longer_side]
        place = (container_low + container_high) / 2
        place[longer_side] = (
            middle_before_food if is_wider_before_food else middle_after_food
        )[longer_side]
        return Point3Dimensional(
            x=place[0],
            y=place[1],
            z=container.center.z,
            reference_frame=self.container,
        )


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = PackDessert(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(f"PackDessert, seed {seed}: {'succeeded' if succeeded else 'failed'}")
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
