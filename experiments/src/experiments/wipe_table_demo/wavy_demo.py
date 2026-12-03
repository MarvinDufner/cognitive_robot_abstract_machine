"""
The HSRB wipes a kitchen table with ridges laid across it, so the tool has to follow a
surface nothing told it about.

The plan is the one of :mod:`experiments.wipe_table_demo.demo`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from coraplex.datastructures.enums import WipingTechnique
from coraplex.plans.executors import PlanExecutor
from experiments.wipe_table_demo.demo import WipeTableDemonstration
from experiments.wiping_demonstration import RidgedSurface
from semantic_digital_twin.robots.hsrb import HSRB

# %% the demonstration


@dataclass
class WipeWavyTableDemonstration(RidgedSurface, WipeTableDemonstration):
    """
    The HSRB wipes the patch of a dining table it reaches first, with ridges across it.
    """

    ros_node_name: str = "wipe_wavy_table_demo_node"
    """
    Name of the node this demonstration talks to ROS under.
    """

    placements: int | None = 1
    """
    Only the place the ridges were laid in front of.
    """

    wipe_speed: float = 0.025
    """
    Slower than the flat table is wiped at, in m/s, because what the press has to
    absorb at a crest grows with the speed the tool is driven into it.
    """

    simulation_time_per_action: timedelta | None = (
        WipeTableDemonstration.simulation_time_per_action
        * (WipeTableDemonstration.wipe_speed / wipe_speed)
    )
    """
    As long per action as the flat demonstration takes at its own speed.
    """

    ridged_span: float | None = 0.95
    """
    How far the crests reach along the lanes, in m: as far as they cover the table's
    long side while every crest still lands on the table.
    """

    ridge_length: float = 0.15
    """
    Length of each ridge, in m: long enough to carry every lane of a patch a parked
    HSRB reaches, and short of the table's edge.
    """


# %% entry point


def main(
    executor_type: type[PlanExecutor] = WipeWavyTableDemonstration.executor_type,
    technique: WipingTechnique = WipeWavyTableDemonstration.technique,
) -> None:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan.
    :param technique: How the tool covers the table.
    """
    WipeWavyTableDemonstration(
        used_robot=HSRB, executor_type=executor_type, technique=technique
    ).run()


if __name__ == "__main__":
    main()
