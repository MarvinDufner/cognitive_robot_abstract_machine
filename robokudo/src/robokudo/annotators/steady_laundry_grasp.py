"""
Holds the laundry grasp steady across the frames of a query stream, so that a robot is
not sent back and forth between tops of nearly the same height.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor

# %% Imports
from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.behaviours.query_stream import QueryStream
from robokudo.cas import CAS
from robokudo.types.laundry import (
    LaundryGraspAnnotation,
    SteadyLaundryGrasp,
    SteadyLaundryGraspAnnotation,
)
from robokudo.types.scene import ObjectHypothesis

# %% annotator


# %% SteadyLaundryGrasp parameters


@dataclass(kw_only=True)
class SteadyLaundryGraspParameters(AnnotatorParameters):
    """
    Parameters of :class:`SteadyLaundryGraspAnnotator`.
    """

    stay_radius: float = field(default_factory=lambda: SteadyLaundryGrasp().stay_radius)
    """
    How far, in metres, a grasp may lie from the held one to count as the
    same spot.

    """

    confirmation_frames: int = field(
        default_factory=lambda: SteadyLaundryGrasp().confirmation_frames
    )
    """
    For how many frames in a row a grasp has to stay elsewhere, or be
    missing, before the held grasp follows.

    """

    history_length: int = field(
        default_factory=lambda: SteadyLaundryGrasp().history_length
    )
    """
    How many of the latest grasps at the held spot are kept to choose from.

    """


# %% SteadyLaundryGrasp descriptor


@dataclass(kw_only=True)
class SteadyLaundryGraspDescriptor(AnnotatorDescriptor[SteadyLaundryGraspParameters]):
    """
    Configuration of :class:`SteadyLaundryGraspAnnotator`.
    """

    parameters: SteadyLaundryGraspParameters = field(
        default_factory=SteadyLaundryGraspParameters.from_defaults
    )
    """
    The settings of the annotator.
    """


@dataclass(kw_only=True, eq=False)
class SteadyLaundryGraspAnnotator(BaseAnnotator[SteadyLaundryGraspDescriptor]):
    """
    Follows the grasp on the laundry lying highest in each frame with a
    :class:`SteadyLaundryGrasp`, starting over with each stream, and annotates the CAS
    with the steady grasp while one is held.
    """

    query_stream: QueryStream
    """
    The stream whose frames the grasp is held across.
    """

    stream_number: int = field(init=False)
    """
    The count of started streams when the steady grasp was last started over.
    """

    steady_grasp: SteadyLaundryGrasp = field(init=False)
    """
    The grasp held across the frames of the current stream.
    """

    def __post_init__(self) -> None:
        """
        :meth:`BaseAnnotator.__post_init__`, then start holding a grasp for the current
        stream.
        """
        super().__post_init__()
        self.stream_number = self.query_stream.started_streams
        self.steady_grasp = self.new_steady_grasp()

    def new_steady_grasp(self) -> SteadyLaundryGrasp:
        """
        :return: A steady grasp holding nothing yet, configured by the descriptor.
        """
        parameters = self.descriptor.parameters
        return SteadyLaundryGrasp(
            stay_radius=parameters.stay_radius,
            confirmation_frames=parameters.confirmation_frames,
            history_length=parameters.history_length,
        )

    def update(self) -> Status:
        """
        Follow this frame's highest grasp and annotate the CAS with the steady grasp.
        """
        if self.query_stream.started_streams != self.stream_number:
            self.stream_number = self.query_stream.started_streams
            self.steady_grasp = self.new_steady_grasp()
        cas = self.get_cas()
        grasps = [
            grasp
            for hypothesis in cas.filter_annotations_by_type(
                type_to_include=ObjectHypothesis
            )
            for grasp in CAS.filter_by_type(
                type_to_include=LaundryGraspAnnotation,
                input_list=hypothesis.annotations,
            )
        ]
        self.steady_grasp.follow(
            grasp=max(grasps, key=lambda grasp: grasp.height_above_floor, default=None)
        )
        steady_grasp = self.steady_grasp.steady_grasp
        if steady_grasp is None:
            self.feedback_message = "No grasp held"
            return Status.SUCCESS
        cas.annotations.append(
            SteadyLaundryGraspAnnotation(source=self.name, grasp=steady_grasp)
        )
        self.feedback_message = "Holding the grasp steady"
        return Status.SUCCESS
