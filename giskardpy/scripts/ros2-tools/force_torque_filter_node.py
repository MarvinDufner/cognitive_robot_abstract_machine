#!/usr/bin/env python3
"""
Republish a force/torque topic through a filter that can be switched while it runs.

Filtering Tracy's left wrist with a median over three readings::

    python3 force_torque_filter_node.py --ros-args \\
        -p topic_in:=/left_arm/force_torque_sensor_broadcaster/wrench \\
        -p mode:=median -p window_length:=3

The filtered wrench is published on ``<topic_in>/filtered`` and the filter in use on
``<topic_in>/filtered/active_filter``. Switch the filter while it runs with, e.g.,
``ros2 param set /force_torque_filter mode pass_through``. A consumer reads the filtered
wrench once its subscription is remapped onto it, e.g. the Giskard server started with
``--ros-args -r <topic_in>:=<topic_in>/filtered``.
"""

from __future__ import annotations

from giskardpy.ros2_tools.force_torque_filter_node import main

# %% running the node

if __name__ == "__main__":
    main()
