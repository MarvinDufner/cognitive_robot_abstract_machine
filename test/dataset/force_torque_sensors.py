"""
Force/torque sensors that belong to no robot, for tests that write readings into a
sensor directly.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.patterns.classproperty import classproperty
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor

# %% a sensor without hardware


@dataclass(eq=False)
class SensorWithoutHardware(ForceTorqueSensor):
    """
    Minimal concrete force/torque sensor, to write readings into without a robot.
    """

    @classproperty
    def frame_name(cls) -> str:
        return "sensor_frame"
