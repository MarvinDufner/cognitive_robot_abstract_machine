"""
Monitors that watch what a force/torque sensor measures.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from cramph.data_types import ObservationStateValues

from cramph.node import SucceedsOnObservingTrue

from giskardpy.motion_statechart.graph_node import (
    MotionNodeArtifacts,
    MotionStatechartNode,
)
from semantic_digital_twin.robots.robot_parts import ForceTorqueSensor
from semantic_digital_twin.world_description.world_entity import Body

# %% watching a tip for contact


@dataclass(eq=False, repr=False, kw_only=True)
class ContactForceReached(SucceedsOnObservingTrue, MotionStatechartNode):
    """
    Observes ``True`` once the force/torque sensor measuring for a link reports a force
    above :attr:`contact_threshold` in enough readings in a row.
    """

    tip_link: Body
    """
    Link whose contact is watched, measured by the sensor closest to it on the chain.
    """

    threshold: float | None = None
    """
    Force magnitude that counts as contact, in N, or ``None`` for the sensor's own :attr
    :`~semantic_digital_twin.robots.robot_parts.ForceTorqueSensor.contact_threshold`.
    """

    confirming_readings: int = 3
    """
    How many readings in a row have to be above :attr:`contact_threshold`.
    """

    _sensor: ForceTorqueSensor | None = field(init=False, default=None, repr=False)
    """
    Sensor resolved from :attr:`tip_link`.
    """

    _readings_counted: int = field(init=False, default=0, repr=False)
    """
    How many readings the sensor had written when this node last took one.
    """

    _readings_above_threshold: int = field(init=False, default=0, repr=False)
    """
    How many of the most recent readings in a row were above :attr:`contact_threshold`.
    """

    _observation: ObservationStateValues = field(
        init=False, default=ObservationStateValues.UNKNOWN, repr=False
    )
    """
    What the last reading was observed as, held while no new one arrives.
    """

    @property
    def contact_threshold(self) -> float:
        """
        The force magnitude that counts as contact, in N.
        """
        if self.threshold is None:
            return self._sensor.contact_threshold
        return self.threshold

    def build_artifacts(self) -> MotionNodeArtifacts:
        """
        Resolve the sensor; the observation is written by :meth:`on_tick`.
        """
        self._sensor = ForceTorqueSensor.measuring_sensor(self.tip_link)
        return MotionNodeArtifacts()

    def on_tick(self) -> ObservationStateValues | None:
        """
        Observe the latest reading; a tick without a new reading keeps the last
        observation.
        """
        if self._sensor.readings_received == self._readings_counted:
            return self._observation
        self._readings_counted = self._sensor.readings_received
        self._observation = self._observe(self._sensor.measured_wrench.force)
        return self._observation

    def _observe(self, force: np.ndarray) -> ObservationStateValues:
        """
        :param force: The force of the reading just taken.
        :return: What it amounts to, judged by its magnitude alone.
        """
        if np.linalg.norm(force) <= self.contact_threshold:
            self._readings_above_threshold = 0
            return ObservationStateValues.FALSE
        self._readings_above_threshold += 1
        if self._readings_above_threshold >= self.confirming_readings:
            return ObservationStateValues.TRUE
        return ObservationStateValues.FALSE

    def on_reset(self) -> None:
        """
        Restarts counting readings and forgets the observation, see
        :meth:`~cramph.node.StatechartNode.on_reset`.
        """
        self._readings_above_threshold = 0
        self._observation = ObservationStateValues.UNKNOWN
        self._readings_counted = self._sensor.readings_received
