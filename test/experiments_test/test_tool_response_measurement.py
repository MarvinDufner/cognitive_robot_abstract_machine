"""
Tests of measuring how a robot's wiping tool responds: what the measurement reports,
and that it reports nothing it did not measure.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from experiments.tool_response.exceptions import ResponseNotMeasuredHereError
from experiments.tool_response.measurement import (
    TracyToolResponseMeasurement,
    ToolResponse,
)
from giskardpy.motion_statechart.tasks.response_tasks import (
    ContactResponse,
    MotionResponse,
)
from semantic_digital_twin.robots.tracy import Tracy

# %% what is reported


@pytest.fixture
def tool_response() -> ToolResponse:
    """
    :return: A tool that follows a motion within 30 ms and reports the force it causes
        80 ms after the motion was commanded.
    """
    return ToolResponse(
        motion=MotionResponse(
            dead_time=timedelta(milliseconds=10),
            time_constant=timedelta(milliseconds=20),
        ),
        contact=ContactResponse(
            response_time=timedelta(milliseconds=80),
            contact_stiffness=1500.0,
            contact_damping=60.0,
        ),
    )


def test_a_force_loop_has_to_tolerate_the_contact_response_time(
    tool_response: ToolResponse,
) -> None:
    """
    A force loop waits from commanding a motion to reading its force, which is what the
    contact measurement measured.
    """
    assert tool_response.response_time == tool_response.contact.response_time


def test_the_sensor_adds_what_the_contact_takes_beyond_the_motion(
    tool_response: ToolResponse,
) -> None:
    """
    What the contact takes beyond following the motion is what the sensor's path adds.
    """
    assert tool_response.sensor_latency == (
        tool_response.contact.response_time - tool_response.motion.response_time
    )


# %% nothing reported that was not measured


def test_a_measurement_that_did_not_run_reports_no_response() -> None:
    """
    A measurement asked for its response before it ran has nothing to report.
    """
    measurement = TracyToolResponseMeasurement(used_robot=Tracy, headless=True)

    with pytest.raises(ResponseNotMeasuredHereError):
        measurement.measured_response()
