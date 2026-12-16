"""
Tracy wipes its bench under one contact force control, with the plan believing the bench
top a given height above where it really is, and the wipe cancelled once the left wrist
feels more than a safe force, after lifting the sponge off the bench. Running it once per control and height error compares
position control with force control::

    python3 -m experiments.tracy_wipe_table_demo.control_comparison --execution real \
        --control position --height-error -0.01
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

from coraplex.demonstrations import ExecutionChoice
from coraplex.plans.executors import PlanExecutor
from experiments.tracy_wipe_table_demo.demo import (
    LeftShift,
    TracyWipeTableDemonstration,
)
from experiments.wiping_demonstration import ContactControl
from giskardpy.motion_statechart.tasks.admittance_tasks import NormalForce
from krrood_spatial_math.spatial_types import Vector3Dimensional
from semantic_digital_twin.robots.tracy import Tracy
from semantic_digital_twin.world import World

# %% a bench the plan misjudges


@dataclass
class TracyWipeMisjudgedBench(TracyWipeTableDemonstration):
    """
    Tracy wipes its bench while the plan believes the bench top lies
    :attr:`height_error` above where its description has it.
    """

    height_error: float = 0.0
    """
    How far above the real bench top the plan believes it is, in m; negative below.
    """

    # About 70 N toward the bench, with the sideways friction measured at 0.7 times that
    # on the real bench. In MuJoCo position control a centimetre too deep peaks at 85 N.
    abort_force: float | None = 85.0
    """
    See :attr:`~experiments.wiping_demonstration.WipingDemonstration.abort_force`.
    """

    abort_retreat: float | None = 0.05
    """
    See :attr:`~experiments.wiping_demonstration.WipingDemonstration.abort_retreat`.
    """

    # On the real bench the sponge slid 1.6 cm into the grip over 36 s at 8 N, and the
    # bare fingers only reached the bench after it had sunk 4.9 cm.
    surface_lost_depth: float | None = 0.03
    """
    See
    :attr:`~experiments.wiping_demonstration.WipingDemonstration.surface_lost_depth`.
    """

    normal_force: NormalForce = field(
        default_factory=lambda: NormalForce(
            # The October offset wipe held 8 N on the real bench; 15 N doubled the
            # friction the grip had to hold and let the sponge slide into it.
            force=Vector3Dimensional(z=8.0),
            # At 300 every 30-50 N stick-slip spike on the real bench lifted the tool
            # at up to 14 cm/s and dropped the force to -10 N.
            damping=300.0,
        )
    )
    """
    See :attr:`~experiments.wiping_demonstration.WipingDemonstration.normal_force`.
    """

    def surface_height(self, world: World) -> float:
        """
        Differs from :meth:`TracyWipeTableDemonstration.surface_height` by
        :attr:`height_error`.
        """
        return super().surface_height(world) + self.height_error


# %% entry point


def main(
    *,
    executor_type: type[PlanExecutor],
    contact_control: ContactControl,
    height_error: float,
    abort_force: float,
    shift_to_the_left: LeftShift = LeftShift.NONE,
) -> None:
    """
    Run one wipe.

    :param executor_type: The executor running the plan.
    :param contact_control: How the wipe controls the contact force.
    :param height_error: How far above the real bench top the plan believes it is, in m.
    :param abort_force: Force magnitude above which the wipe cancels the plan, in N.
    :param shift_to_the_left: How far the patch is moved to the left.
    """
    demonstration = TracyWipeMisjudgedBench(
        used_robot=Tracy,
        executor_type=executor_type,
        contact_control=contact_control,
        height_error=height_error,
        abort_force=abort_force,
        shift_to_the_left=shift_to_the_left,
    )
    # The descent has to reach the real bench however high the plan believes it is, and
    # the tool may sink that much further below its path.
    demonstration.descent_overshoot += max(0.0, height_error)
    demonstration.surface_lost_depth += max(0.0, height_error)
    demonstration.run()


def run_from_command_line() -> None:
    """
    Parse the switches and run one wipe.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execution",
        type=ExecutionChoice,
        choices=[ExecutionChoice.PHYSICALLY_SIMULATED, ExecutionChoice.REAL],
        default=ExecutionChoice.PHYSICALLY_SIMULATED,
        help="Where the plan runs: in MuJoCo, or on the real robot.",
    )
    parser.add_argument(
        "--control",
        type=ContactControl,
        choices=list(ContactControl),
        default=ContactControl.POSITION,
        help="How the wipe controls the contact force.",
    )
    parser.add_argument(
        "--height-error",
        type=float,
        default=0.0,
        help="How far above the real bench top the plan believes it is, in m.",
    )
    parser.add_argument(
        "--abort-force",
        type=float,
        default=TracyWipeMisjudgedBench.abort_force,
        help="Force magnitude above which the wipe cancels the plan, in N.",
    )
    LeftShift.add_command_line_option(parser=parser)
    arguments = parser.parse_args()
    main(
        executor_type=arguments.execution.executor_type,
        contact_control=arguments.control,
        height_error=arguments.height_error,
        abort_force=arguments.abort_force,
        shift_to_the_left=arguments.shift_to_the_left,
    )


if __name__ == "__main__":
    run_from_command_line()
