"""
RoboCasa's PickPlaceCounterToStandMixer, performed by the HSR in MuJoCo: pick the food
from the counter and drop it into the bowl of the stand mixer, whose head is tilted up.

Run it with::

    python -m experiments.hsr_robocasa.pick_place_counter_to_stand_mixer [SEED]
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import timedelta

from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import MoveManipulatorAction
from cramph.node import StatechartNode
from krrood_spatial_math.spatial_types import Point3Dimensional, Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.contact import ContactStiffness
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from semantic_digital_twin.world_description.world_entity import Body

from experiments.hsr_robocasa.pick_place_task import HSRPickPlaceTask

# %% the task


@dataclass(kw_only=True)
class PickPlaceCounterToStandMixer(HSRPickPlaceTask):
    """
    Pick the food from the counter beside the stand mixer and drop it into the bowl: the
    HSR backs out with the food, raises it above the rim in front of the mixer and
    drives in over the bowl.
    """

    release_clearance: float = 0.02
    """
    As :attr:`HSRPickPlaceTask.release_clearance`, above the rim of the bowl.
    """

    carrying_clearance: float = 0.05
    """
    How far in front of the mixer the food is carried past it, in metres.
    """

    lowest_grasp_height: float | None = 0.025
    """
    As :attr:`HSRPickPlaceTask.lowest_grasp_height`.
    """

    fingertip_stiffness: ContactStiffness = field(
        default_factory=lambda: ContactStiffness(
            time_constant=timedelta(milliseconds=2)
        )
    )
    """
    As :attr:`HSRPickPlaceTask.fingertip_stiffness`, stiff enough that the fingertips do
    not sink into a food of a few grams, which would stay stuck to one of them.
    """

    # %% the mixer

    @property
    def faced_fixture(self) -> Body:
        """
        The counter the mixer stands on.
        """
        return self.counter_under(fixture=self.environment.stand_mixer)

    def stand_in(self, *, world: World) -> Body:
        """
        :return: The foot and the column of the mixer.
        """
        return world.get_body_by_name(name=self.environment.stand_mixer.root_body)

    def bowl_in(self, *, world: World) -> Body:
        """
        :return: The bowl of the mixer, open at its top.
        """
        return world.get_body_by_name(
            name=f"{self.environment.stand_mixer.naming_prefix}bowl"
        )

    def mixer_parts_in(self, *, world: World) -> list[Body]:
        """
        :return: The parts of the mixer, its tilted head included.
        """
        return [
            body
            for body in world.get_kinematic_structure_entities_of_branch(
                root=self.stand_in(world=world)
            )
            if isinstance(body, Body) and body.has_collision()
        ]

    def boxes_beside_object(self, *, world: World) -> list[VolumetricBoundingBox]:
        """
        :return: The boxes of the stand and of the bowl, next to which the food lies. The
            tilted head is higher than the hand comes down.
        """
        return [
            body.collision.bounding_box_collection_in_frame(
                reference_frame=world.root
            ).bounding_box()
            for body in (self.stand_in(world=world), self.bowl_in(world=world))
        ]

    # %% where the food is let go

    def goal_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :return: Over the middle of the inside of the bowl, above its rim.
        """
        [(_, x_corner, y_corner, _)] = self.environment.stand_mixer.get_int_sites(
            relative=False
        ).values()
        x, y, _ = (x_corner + y_corner) / 2
        return self.release_pose(
            x=x,
            y=y,
            support_height=self.extent(body=self.bowl_in(world=world)).max_z,
            world=world,
        )

    def release_descent(self, *, world: World) -> float:
        """
        :return: 0, since the food is carried as high as it is let go.
        """
        return 0.0

    # %% carrying the food

    def carrying_retreat(self, *, world: World) -> float:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: How far the HSR backs out with the food, in metres, until the food is
            :attr:`carrying_clearance` in front of the mixer.
        """
        mixer_front = min(
            self.extent_along_heading(body=body, world=world).nearest
            for body in self.mixer_parts_in(world=world)
        )
        food_back = self.extent_along_heading(
            body=self.moved_object, world=world
        ).farthest
        return max(0.0, food_back - mixer_front + self.carrying_clearance)

    def carrying_grasp_pose(self, *, world: World) -> Pose3Dimensional:
        """
        :param world: The world holding the HSR and the kitchen.
        :return: The grasp frame once the HSR backed out by :meth:`carrying_retreat` and
            raised the food as high as :meth:`goal_pose`.
        """
        x, y = -self.carrying_retreat(world=world) * self.facing
        raised = float(
            self.goal_pose(world=world).position.z
            - self.moved_object.global_pose.position.z
        )
        return self.moved_grasp(
            grasp=self.grasp(graspable=self.graspable_in(world=world)),
            x=x,
            y=y,
            z=raised,
        ).world_T_grasp

    def backed_out_standing_pose(
        self, *, point: Point3Dimensional, world: World
    ) -> Pose2Dimensional:
        """
        :param point: What the HSR's hand would reach, in the kitchen's frame.
        :param world: The world holding the HSR and the kitchen.
        :return: :meth:`standing_pose_facing` ``point``, :meth:`carrying_retreat`
            farther back.
        """
        standing_pose = self.standing_pose_facing(point=point, world=world)
        x, y = -self.carrying_retreat(world=world) * self.facing
        return Pose2Dimensional.from_xy_yaw(
            x=float(standing_pose.x) + x,
            y=float(standing_pose.y) + y,
            yaw=self.heading,
            reference_frame=world.root,
        )

    def steps_before_carrying(self, *, arm: Arm, world: World) -> list[StatechartNode]:
        """
        As :meth:`HSRPickPlaceTask.steps_before_carrying`: back out, raise the food
        above the rim of the bowl and drive sideways until the HSR is in front of the
        bowl.
        """
        return [
            NavigateAction(
                planar_goal_pose=self.backed_out_standing_pose(
                    point=self.moved_object.global_pose.position, world=world
                )
            ),
            MoveManipulatorAction(
                arm=arm,
                goal_pose=arm.end_effector.tool_frame_goal_for_grasp(
                    grasp_pose=self.carrying_grasp_pose(world=world)
                ),
            ),
            NavigateAction(
                planar_goal_pose=self.backed_out_standing_pose(
                    point=self.goal_pose(world=world).position, world=world
                )
            ),
        ]


# %% running it


def main(*, seed: int = 0, headless: bool = False) -> bool:
    """
    Run the task and report whether RoboCasa counts it as done at its end.

    :param seed: The seed RoboCasa samples the task's objects and their places with.
    :param headless: Whether the physics runs without a viewer.
    :return: Whether the task succeeded.
    """
    task = PickPlaceCounterToStandMixer(seed=seed, headless=headless)
    succeeded = task.is_successful(world=task.run())
    print(
        f"PickPlaceCounterToStandMixer, seed {seed}: "
        f"{'succeeded' if succeeded else 'failed'}"
    )
    return succeeded


if __name__ == "__main__":
    main(seed=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
