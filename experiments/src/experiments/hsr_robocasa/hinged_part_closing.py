"""
Closing a hinged part of an appliance, such as a door or a lid, by pushing it shut along
its arc with the HSR's closed hand.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.geometry import VolumetricBoundingBox
from krrood_spatial_math.spatial_types import Point3Dimensional

from experiments.hsr_robocasa.pressing import HandPlacement, HSRPressingTask

# %% pushing a hinged part shut


@dataclass(kw_only=True)
class HSRHingedPartClosingTask(HSRPressingTask, ABC):
    """
    Push a hinged part of the appliance, closed at its hinge's lower limit, shut along
    its arc: the closed fingers press one point of the part and follow that point as the
    part turns shut, ending past where the point rests once the part is shut.
    """

    approach_distance: float = 0.05
    """
    How far, in metres, before the pushed point the fingers stop before they push.
    """

    push_steps: int = 6
    """
    Into how many equal turns of the part the push along its arc is divided.
    """

    closing_depth: float = 0.005
    """
    How far, in metres, past where the pushed point rests once the part is shut the
    fingers push at the end, so that the part, not the arm's tolerance, ends the push.
    """

    closing_turn: float = 0.01
    """
    The turn of the hinge, in radians, over which the direction the pushed point moves
    in as the part closes is measured.
    """

    @abstractmethod
    def hinge_in(self, *, world: World) -> ActiveConnection1DOF:
        """
        :return: The hinge of the pushed part, closed at its lower limit.
        """

    @abstractmethod
    def pushed_point_when_closed(self, *, world: World) -> np.ndarray:
        """
        :return: The point of the part the fingers press, in the kitchen's frame, as it
            is once the part is shut.
        """

    def pressed_point(self, *, world: World) -> Point3Dimensional:
        """
        :return: Where the fingers first press the open part.
        """
        hinge = self.hinge_in(world=world)
        x, y, z = self.pushed_point_at(opening=hinge.position, world=world)
        return Point3Dimensional(x=x, y=y, z=z, reference_frame=world.root)

    def hand_placements(
        self, *, world: World, fingers: VolumetricBoundingBox
    ) -> list[HandPlacement]:
        """
        Before the pushed point of the open part, then pressing it at the openings the
        part passes through as it shuts, the fingers' side that leads in the direction
        the point moves against it, ending past where it rests once the part is shut.
        """
        opening = self.hinge_in(world=world).position
        first_direction = self.closing_direction_at(opening=opening, world=world)
        placements = [
            HandPlacement(
                position=self.pushed_point_at(opening=opening, world=world)
                - (
                    self.approach_distance
                    + self.leading_extent(fingers=fingers, direction=first_direction)
                )
                * first_direction,
                touches_the_appliance=False,
            )
        ]
        for step in range(1, self.push_steps + 1):
            step_opening = opening * (1 - step / self.push_steps)
            direction = self.closing_direction_at(opening=step_opening, world=world)
            depth = self.closing_depth if step == self.push_steps else 0.0
            placements.append(
                HandPlacement(
                    position=self.pushed_point_at(opening=step_opening, world=world)
                    - (
                        self.leading_extent(fingers=fingers, direction=direction)
                        - depth
                    )
                    * direction,
                    touches_the_appliance=True,
                )
            )
        return placements

    def pushed_point_at(self, *, opening: float, world: World) -> np.ndarray:
        """
        :return: Where the point :meth:`pushed_point_when_closed` names is, in the
            kitchen's frame, with the part open by ``opening``.
        """
        return self.point_on_part_at(
            point=self.pushed_point_when_closed(world=world),
            opening=opening,
            world=world,
        )

    def point_on_part_at(
        self, *, point: np.ndarray, opening: float, world: World
    ) -> np.ndarray:
        """
        :return: Where the point of the part that is at the kitchen-frame ``point`` once
            the part is shut is, with the part open by ``opening``.
        """
        hinge = self.hinge_in(world=world)
        part = hinge.child
        with world.reset_state_context():
            hinge.position = hinge.dof.limits.lower.position
            part_T_point = np.linalg.inv(part.global_pose.to_np()) @ np.array(
                [*point, 1.0]
            )
            hinge.position = opening
            return (part.global_pose.to_np() @ part_T_point)[:3]

    def closing_direction_at(self, *, opening: float, world: World) -> np.ndarray:
        """
        :return: The unit vector, in the kitchen's frame, the pushed point moves along
            as the part closes from ``opening``.
        """
        lower = self.hinge_in(world=world).dof.limits.lower.position
        closer = max(lower, opening - self.closing_turn)
        movement = self.pushed_point_at(
            opening=closer, world=world
        ) - self.pushed_point_at(opening=closer + self.closing_turn, world=world)
        return movement / np.linalg.norm(movement)

    def leading_extent(
        self, *, fingers: VolumetricBoundingBox, direction: np.ndarray
    ) -> float:
        """
        :return: How far the closed fingers reach from their tool frame along the
            kitchen-frame ``direction``, with the hand held as
            :meth:`~experiments.hsr_robocasa.pressing.HSRPressingTask.pressing_hand_pose`
            holds it.
        """
        in_tool = self.hand_axes.T @ direction
        return float(
            sum(
                max(lower * component, upper * component)
                for lower, upper, component in zip(
                    (fingers.min_x, fingers.min_y, fingers.min_z),
                    (fingers.max_x, fingers.max_y, fingers.max_z),
                    in_tool,
                )
            )
        )


# %% pushing a lid shut


@dataclass(kw_only=True)
class HSRLidClosingTask(HSRHingedPartClosingTask, ABC):
    """
    Push a lid, which lies on top of the appliance once shut, closed: the fingers press
    the middle of its upper face, part of the way from its hinge to its free edge.
    """

    pushed_fraction: float = 0.7
    """
    How far along the lid, from its hinge (0) to its free edge (1), the fingers press.
    """

    def pushed_point_when_closed(self, *, world: World) -> np.ndarray:
        """
        The free edge is the edge of the lid's upper face that moves the most as the lid
        opens.
        """
        hinge = self.hinge_in(world=world)
        lid = hinge.child
        with world.reset_state_context():
            hinge.position = hinge.dof.limits.lower.position
            closed = lid.collision.bounding_box_collection_in_frame(
                reference_frame=world.root
            ).bounding_box()
            middle_x = (closed.min_x + closed.max_x) / 2
            middle_y = (closed.min_y + closed.max_y) / 2
            edges = [
                np.array([x, y, closed.max_z])
                for x, y in (
                    (closed.min_x, middle_y),
                    (closed.max_x, middle_y),
                    (middle_x, closed.min_y),
                    (middle_x, closed.max_y),
                )
            ]
        moved = [
            float(
                np.linalg.norm(
                    self.point_on_part_at(
                        point=edge, opening=hinge.dof.limits.upper.position, world=world
                    )
                    - edge
                )
            )
            for edge in edges
        ]
        free_edge = int(np.argmax(moved))
        hinge_edge = free_edge ^ 1
        return edges[hinge_edge] + self.pushed_fraction * (
            edges[free_edge] - edges[hinge_edge]
        )
