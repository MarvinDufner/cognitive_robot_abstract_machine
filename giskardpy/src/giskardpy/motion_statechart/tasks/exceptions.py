"""
Errors the force-control and response-measurement tasks raise while they are set up or
run.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from cramph.exceptions import NodeInitializationError
from giskardpy.motion_statechart.exceptions import MotionStatechartError
from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from datetime import timedelta

    from giskardpy.motion_statechart.graph_node import MotionStatechartNode
    from giskardpy.motion_statechart.tasks.admittance_tasks import AdmittanceParameter
    from krrood_spatial_math.spatial_types import Vector3Dimensional
    from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor


# %% admittance parameters


@dataclass
class NonPositiveVirtualMassError(NodeInitializationError):
    """
    Raised when an admittance is given a virtual mass that is not positive on every
    axis, which no integration step can keep stable.
    """

    mass: Vector3Dimensional
    """
    The rejected virtual mass.
    """

    def error_message(self) -> str:
        return (
            f'Admittance "{self.node.unique_name}" was given the virtual mass '
            f"{self.mass.to_np()[:3].flatten()}, which is not positive on every axis."
        )

    def suggest_correction(self) -> str:
        return "Give every axis of the mass a value greater than zero."


@dataclass
class NonPositiveContactSettlingTimeError(NodeInitializationError):
    """
    Raised when an admittance is given a contact settling time that is not positive,
    with which where it has found contact would not follow the offset.
    """

    contact_settling_time: float
    """
    The rejected time, in s.
    """

    def error_message(self) -> str:
        return (
            f'Admittance "{self.node.unique_name}" was given the contact settling time '
            f"{self.contact_settling_time} s, which is not positive."
        )

    def suggest_correction(self) -> str:
        return "Give the contact settling time a value greater than zero."


@dataclass
class NegativeAdmittanceParameterError(NodeInitializationError):
    """
    Raised when an admittance is given a damping, stiffness or maximum offset that is
    negative on some axis.
    """

    parameter: AdmittanceParameter
    """
    The rejected parameter.
    """

    value: Vector3Dimensional
    """
    The value it was given.
    """

    def error_message(self) -> str:
        return (
            f'Admittance "{self.node.unique_name}" was given the {self.parameter} '
            f"{self.value.to_np()[:3].flatten()}, which is negative on some axis."
        )

    def suggest_correction(self) -> str:
        return f"Give every axis of the {self.parameter} a value of at least zero."


@dataclass
class NonPositiveLeadingForceError(NodeInitializationError):
    """
    Raised when a hand guidance is given a leading force that is not positive, below
    which every reading, noise included, would lead the hand.
    """

    leading_force: float
    """
    The rejected force, in N.
    """

    def error_message(self) -> str:
        return (
            f'Hand guidance "{self.node.unique_name}" was given the leading force '
            f"{self.leading_force} N, which is not positive."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the leading force a value above what the sensor reads while nobody "
            "touches the hand."
        )


# %% directions


@dataclass
class ZeroDirectionError(NodeInitializationError):
    """
    Raised when a node is given a direction of zero length, which points nowhere.
    """

    direction: Vector3Dimensional
    """
    The rejected direction.
    """

    def error_message(self) -> str:
        return (
            f'"{self.node.unique_name}" was given the direction '
            f"{self.direction.to_np()[:3].flatten()}, which has no length."
        )

    def suggest_correction(self) -> str:
        return "Give a direction of any length other than zero."


# %% force windows


@dataclass
class UnboundedForceWindowError(NodeInitializationError):
    """
    Raised when a contact force window is given neither a minimum nor a maximum force,
    so that it would constrain nothing.
    """

    def error_message(self) -> str:
        return (
            f'Contact force window "{self.node.unique_name}" was given neither a '
            f"minimum nor a maximum force."
        )

    def suggest_correction(self) -> str:
        return (
            "Give a maximum force to cap the contact force, a minimum force to keep the "
            "contact, or both."
        )


@dataclass
class InvertedForceWindowError(NodeInitializationError):
    """
    Raised when a contact force window is given a minimum force above its maximum force,
    which no force satisfies.
    """

    minimum_force: float
    """
    The rejected minimum force, in N.
    """

    maximum_force: float
    """
    The rejected maximum force, in N.
    """

    def error_message(self) -> str:
        return (
            f'Contact force window "{self.node.unique_name}" was given the minimum force '
            f"{self.minimum_force} N, above its maximum force {self.maximum_force} N."
        )

    def suggest_correction(self) -> str:
        return "Give a minimum force no greater than the maximum force."


@dataclass
class NonPositiveDampingError(NodeInitializationError):
    """
    Raised when a node that moves a tip for a force is given a damping that is not
    positive, with which no force maps to a velocity.
    """

    damping: float
    """
    The rejected damping, in N s/m.
    """

    def error_message(self) -> str:
        return (
            f'"{self.node.unique_name}" was given the damping {self.damping} N s/m, '
            f"which is not positive."
        )

    def suggest_correction(self) -> str:
        return "Give the damping a value greater than zero."


# %% holding a force along the surface normal


@dataclass
class NonPositiveLeadTimeError(NodeInitializationError):
    """
    Raised when a force loop is asked to predict its force a time ahead that is not
    positive, which predicts nothing.
    """

    lead_time: timedelta
    """
    The rejected lead time.
    """

    def error_message(self) -> str:
        return (
            f'"{self.node.unique_name}" was given the lead time {self.lead_time}, '
            f"which is not positive."
        )

    def suggest_correction(self) -> str:
        return "Give the lead time a value greater than zero, or leave the lead out."


@dataclass
class NonPositiveContactStiffnessError(NodeInitializationError):
    """
    Raised when a force loop is asked to predict its force from a contact stiffness that
    is not positive, with which no motion changes the force.
    """

    contact_stiffness: float
    """
    The rejected stiffness, in N/m.
    """

    def error_message(self) -> str:
        return (
            f'"{self.node.unique_name}" was given the contact stiffness '
            f"{self.contact_stiffness} N/m, which is not positive."
        )

    def suggest_correction(self) -> str:
        return "Give the contact stiffness a value greater than zero."


@dataclass
class ZeroNormalForceError(NodeInitializationError):
    """
    Raised when a hybrid force trajectory is asked to hold no force, which names no
    direction to hold it along.
    """

    def error_message(self) -> str:
        return (
            f'Hybrid force trajectory "{self.node.unique_name}" was asked to hold a '
            f"force of zero, which names no direction."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the force the direction the surface pushes the tool in and the "
            "magnitude to hold, or follow the trajectory without a force."
        )


@dataclass
class SurfaceLostError(MotionStatechartError):
    """
    Raised when a tool held against a surface by force alone has moved further beyond
    its trajectory than the surface may lie, so it no longer touches the surface.
    """

    node: MotionStatechartNode
    """
    The node that lost the surface.
    """

    depth: float
    """
    How far beyond the trajectory the tool has moved, in m.
    """

    maximum_depth: float
    """
    How far beyond the trajectory the surface may lie, in m.
    """

    def error_message(self) -> str:
        return (
            f'"{self.node.unique_name}" moved {self.depth:.3f} m beyond its trajectory, '
            f"further than the {self.maximum_depth:.3f} m the surface may lie beyond it."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the trajectory lies on the surface and inside its edges, or "
            "allow a greater depth if the surface may lie further from where it is "
            "modelled."
        )


# %% reading the force/torque sensor


@dataclass
class SilentForceTorqueSensorError(MotionStatechartError):
    """
    Raised when a node reading a force/torque sensor has gone longer than it may without
    a new reading.
    """

    sensor: ForceTorqueSensor
    """
    The sensor that published nothing.
    """

    silence: timedelta
    """
    How long it has not published for.
    """

    def error_message(self) -> str:
        return (
            f"{self.sensor.name} published no reading for "
            f"{self.silence.total_seconds():.2f} s."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the sensor's driver, and any node compensating its readings, "
            "are still running and publishing on the topic the annotation names."
        )


# %% response measurements


@dataclass
class TooShortResponseMeasurementError(DataclassException):
    """
    Raised when a response measurement recorded too few ticks to fit a response to every
    delay it considers.
    """

    ticks: int
    """
    How many ticks were recorded.
    """

    longest_delay: timedelta
    """
    The longest delay the fit considers.
    """

    def error_message(self) -> str:
        return (
            f"A response measurement of {self.ticks} ticks is too short to fit a "
            f"response delayed by up to {self.longest_delay}."
        )

    def suggest_correction(self) -> str:
        return "Measure for longer, or consider a shorter longest delay."


@dataclass
class NoContactResponseFitError(DataclassException):
    """
    Raised when every response time a contact response measurement considers explains
    the recorded force only with a negative damping, which no contact has.
    """

    def error_message(self) -> str:
        return (
            "No response time explains the recorded force with a spring and a damper "
            "that a contact could have."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the tool stayed pressed against the surface while it was "
            "measured, and that the force read is the one along the surface normal."
        )


@dataclass
class ContactLostDuringMeasurementError(MotionStatechartError):
    """
    Raised when the tool of a contact response measurement left the surface while it was
    measured, so the force it recorded is not the contact's.
    """

    node: MotionStatechartNode
    """
    The measurement that lost contact.
    """

    def error_message(self) -> str:
        return (
            f'"{self.node.unique_name}" lost contact with the surface while it was '
            f"measured."
        )

    def suggest_correction(self) -> str:
        return (
            "Start the measurement in contact, aim for a higher target force or move "
            "the tool more slowly."
        )
