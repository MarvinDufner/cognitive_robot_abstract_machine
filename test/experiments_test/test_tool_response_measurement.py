"""
Tests of measuring how a robot's wiping tool responds: the plan the measurement runs,
what it reports, and that it reports nothing it did not measure.
"""

from __future__ import annotations

import numpy as np
import pytest

from coraplex.plans.executors import PhysicallySimulatedPlanExecutor
from coraplex.robot_plans.actions.composite.tool_based import (
    LowerUntilContactAction,
    MeasureContactResponseAction,
    MeasureMotionResponseAction,
)
from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
)
from cramph.context import StatechartContext
from cramph.node import StatechartNode
from experiments.tool_response.exceptions import ResponseNotMeasuredHereError
from experiments.tool_response.measurement import (
    HSRBToolResponseMeasurement,
    ToolResponse,
    ToolResponseMeasurement,
    TracyToolResponseMeasurement,
)
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.tracy import Tracy

from ..pytest_environment import runs_in_continuous_integration

# %% the plan the measurement runs


def measurement_steps(measurement: ToolResponseMeasurement) -> list[StatechartNode]:
    """
    :param measurement: The measurement whose plan is built.
    :return: The plan's steps in the order they run.
    """
    world = measurement.build_simulated_world()
    context = StatechartContext.with_extensions(
        world=world, extensions=measurement.build_context_extensions(world=world)
    )
    return measurement.build_statechart(context=context).nodes[0].nodes


@pytest.mark.parametrize(
    "measurement, preparation_type",
    [
        (TracyToolResponseMeasurement(used_robot=Tracy, headless=True), ParkArmsAction),
        (HSRBToolResponseMeasurement(used_robot=HSRB, headless=True), NavigateAction),
    ],
)
def test_the_contact_is_measured_on_the_surface_and_the_motion_clear_of_it(
    measurement: ToolResponseMeasurement, preparation_type: type[StatechartNode]
) -> None:
    """
    After bringing the tool to the patch the measurement sets it down, measures the
    contact there, lifts the tool clear of the surface and then measures its motion.
    """
    steps = measurement_steps(measurement)

    assert isinstance(steps[0], preparation_type)
    assert [type(step) for step in steps[-4:]] == [
        LowerUntilContactAction,
        MeasureContactResponseAction,
        MoveManipulatorAction,
        MeasureMotionResponseAction,
    ]


def test_the_tool_is_lifted_by_the_clearance_away_from_the_surface() -> None:
    """
    Between the two measurements the tool moves back along its own z axis, which points
    into the surface, by the clearance.
    """
    measurement = TracyToolResponseMeasurement(used_robot=Tracy, headless=True)

    lift = measurement_steps(measurement)[-2]

    np.testing.assert_allclose(
        lift.target_pose.to_np()[:3, 3], [0.0, 0.0, -measurement.clearance]
    )
    assert lift.target_pose.reference_frame is lift.end_effector.tool_frame


# %% what is reported


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_simulated_measurement_reports_the_response_it_found() -> None:
    """
    A measurement run in the physics simulation reports both responses it measured.
    """
    measurement = TracyToolResponseMeasurement(
        used_robot=Tracy,
        executor_type=PhysicallySimulatedPlanExecutor,
        headless=True,
    )

    measurement.run()

    response = measurement.measured_response()
    assert response == ToolResponse(
        motion=measurement._motion_measurement.measurement.response,
        contact=measurement._contact_measurement.measurement.response,
    )


# %% nothing reported that was not measured


def test_a_measurement_that_did_not_run_reports_no_response() -> None:
    """
    A measurement asked for its response before it ran has nothing to report.
    """
    measurement = TracyToolResponseMeasurement(used_robot=Tracy, headless=True)

    with pytest.raises(ResponseNotMeasuredHereError):
        measurement.measured_response()
