"""
Tracy wipes its bench with ridges laid across the wiped patch, so the tool has to follow
a surface nothing told it about.

The plan is the one of :mod:`experiments.tracy_wipe_table_demo.demo`.
"""

from __future__ import annotations

from dataclasses import dataclass

from coraplex.datastructures.enums import WipingTechnique
from coraplex.plans.executors import PlanExecutor
from experiments.tracy_wipe_table_demo.demo import TracyWipeTableDemonstration
from experiments.wiping_demonstration import RidgedSurface
from semantic_digital_twin.robots.tracy import Tracy

# %% the demonstration


@dataclass
class TracyWipeWavyBenchDemonstration(RidgedSurface, TracyWipeTableDemonstration):
    """
    Tracy wipes a bench with ridges across the patch it wipes.
    """

    ros_node_name: str = "tracy_wipe_wavy_bench_demo_node"
    """
    Name of the node this demonstration talks to ROS under.
    """


# %% entry point


def main(
    executor_type: type[PlanExecutor] = TracyWipeWavyBenchDemonstration.executor_type,
    technique: WipingTechnique = TracyWipeWavyBenchDemonstration.technique,
) -> None:
    """
    Run the demonstration.

    :param executor_type: The executor running the plan.
    :param technique: How the tool covers the patch.
    """
    TracyWipeWavyBenchDemonstration(
        used_robot=Tracy, executor_type=executor_type, technique=technique
    ).run()


if __name__ == "__main__":
    main()
