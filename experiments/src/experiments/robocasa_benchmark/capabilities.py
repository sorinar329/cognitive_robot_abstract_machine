"""
What a robot has to be able to do to perform a RoboCasa365 kitchen task.
"""

from __future__ import annotations

from enum import StrEnum

# %% capabilities


class Capability(StrEnum):
    """
    One thing a robot has to be able to do to perform a kitchen task.

    The first seven are the manipulation skills RoboCasa365 builds its atomic tasks on;
    its eighth skill, navigation, is :attr:`MOBILITY`. The motions after them occur only
    in the subtasks of composite tasks.
    """

    PICK_AND_PLACE = "pick_and_place"
    """
    Picking an object up and putting it down somewhere else.
    """

    OPENING_AND_CLOSING_DOORS = "opening_and_closing_doors"
    """
    Swinging a hinged part open or shut: a door, a lid or a stand mixer's head.
    """

    OPENING_AND_CLOSING_DRAWERS = "opening_and_closing_drawers"
    """
    Pulling a sliding part out or pushing it in: a drawer or a rack.
    """

    TURNING_LEVERS = "turning_levers"
    """
    Moving a lever: a faucet handle, a sink spout or a toaster's or kettle's switch.
    """

    TURNING_KNOBS = "turning_knobs"
    """
    Turning a dial: a stove knob or an oven's, toaster oven's or stand mixer's dial.
    """

    PRESSING_BUTTONS = "pressing_buttons"
    """
    Pressing a button on an appliance.
    """

    INSERTION = "insertion"
    """
    Fitting a held object into or onto another one so that it seats, such as a lid.
    """

    POURING = "pouring"
    """
    Tilting a held container so that its contents fall out.
    """

    STIRRING = "stirring"
    """
    Moving a held utensil around inside a container.
    """

    WIPING = "wiping"
    """
    Rubbing a held sponge or brush across a surface.
    """

    MOVING_A_HELD_OBJECT_IN_PLACE = "moving_a_held_object_in_place"
    """
    Shaking, turning or pressing a held object where it is instead of carrying it away.
    """

    MOBILITY = "mobility"
    """
    Driving the robot's base during the task, as RoboCasa marks a task as mobile.
    """

    REACHING_WALL_MOUNTED_FIXTURES = "reaching_wall_mounted_fixtures"
    """
    Reaching into a fixture that hangs above the counters.

    RoboCasa's cabinets hang there, at 1.39 m in its target kitchens.
    """
