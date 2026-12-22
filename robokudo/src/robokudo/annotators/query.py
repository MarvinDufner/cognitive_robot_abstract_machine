"""
Query handling annotator for RoboKudo.

This module provides an annotator that handles queries from external ROS nodes.
It supports:

* Spawning an action server for query handling
* Type-agnostic query processing
* Asynchronous query response
* Integration with ROS action system
* CAS annotation with query data

The module is used for:

* External system integration
* Query-based perception
* Interactive perception tasks
* Asynchronous data exchange
"""

# %% Imports
from __future__ import annotations

import logging
import queue
import time
from enum import StrEnum
from dataclasses import dataclass, field
from threading import Event

import rclpy
from geometry_msgs.msg import PoseStamped
from krrood.patterns.called_positionally import called_positionally

from py_trees.blackboard import Blackboard
from py_trees.common import Status
from rclpy.action import CancelResponse, GoalResponse
from rclpy.action.server import ActionServer, ServerGoalHandle
from rclpy.node import Node
from robokudo_msgs.action import Query
from robokudo_msgs.msg import ObjectDesignator
from typing_extensions import TYPE_CHECKING, Any

from robokudo.annotators.core import BaseAnnotator
from robokudo.annotators.exceptions import QueryServerNotStarted
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.defs import LOGGING_IDENTIFIER_QUERY, PACKAGE_NAME
from robokudo.identifier import BBIdentifier
from robokudo.types.annotation import (
    BoundingBox3DAnnotation,
    Classification,
    Cuboid,
    Cylinder,
    LocationAnnotation,
    PoseAnnotation,
    PositionAnnotation,
    SemanticColor,
    Shape,
    Sphere,
    StampedPoseAnnotation,
    StampedPositionAnnotation,
)
from robokudo.types.cv import BoundingBox3D
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.annotation_conversion import (
    BoundingBox3DForShapeSizeConverter,
    Classification2ODConverter,
    Cuboid2ODConverter,
    Cylinder2ODConverter,
    Location2ODConverter,
    Pose2ODConverter,
    Position2ODConverter,
    SemanticColor2ODConverter,
    Shape2ODConverter,
    Sphere2ODConverter,
    StampedPose2ODConverter,
    StampedPosition2ODConverter,
)
from robokudo.utils.error_handling import (
    clear_blackboard_exception,
    get_blackboard_exception,
    has_blackboard_exception,
)
from robokudo.utils.query import ObjectHypothesisQueryMatcher, QueryHandler

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from robokudo.utils.annotation_conversion import Annotation2ODConverter


@dataclass(kw_only=True, eq=False)
class QueryAnnotator(BaseAnnotator):
    """
    Handle external queries through ROS action server.

    This Annotator spawns an Action Server that listens for Queries from external ROS
    nodes. It will then annotate the CAS and put the Query into CASViews.QUERY. The
    Annotator and the Actionserver are type-agnostic, which means that you are not bound
    to a specific type of query. You can pass these from your AE to this QueryAnnotator.
    """

    feedback_instance: Query.Feedback = field(init=False, repr=False)
    """Feedback message prepared for the active query."""

    result_instance: Query.Result = field(init=False, repr=False)
    """Result message prepared for the active query."""

    action_server: ActionServer | None = field(default=None, init=False, repr=False)
    """Action server placeholder."""

    def __post_init__(self) -> None:
        """Initialize annotator resources after :meth:`robokudo.annotators.core.BaseAnnotator.__post_init__`."""
        super().__post_init__()

        self.feedback_instance = Query.Feedback()
        self.result_instance = Query.Result()

    def setup(self, **kwargs: Any) -> None:
        """
        Ensure that the Query Server is spawned early on, directly after PPT creation.
        """
        self.initialise()

    def initialise(self) -> None:
        """
        Initialize query handling.

        Sets up the action server if not already initialized. Stores server instance on
        blackboard for access by other nodes.
        """
        logger.debug(f"{self.__class__.__name__}.initialise()")
        blackboard = Blackboard()
        if not blackboard.exists(BBIdentifier.QUERY_SERVER):
            query_action_server = QueryActionServer(name="query")
            blackboard.set(BBIdentifier.QUERY_SERVER, query_action_server)

        blackboard.set(BBIdentifier.QUERY_SERVER_IN_PIPELINE, True)

        self.action_server = blackboard.get(BBIdentifier.QUERY_SERVER)

    def update(self) -> Status:
        """
        Process new queries and update CAS.

        Checks for new queries from action server and updates CAS if found. Provides
        feedback about query status.

        :return: SUCCESS if query processed, RUNNING if waiting
        """
        logger.debug(f"{self.__class__.__name__}.update()")

        if self.action_server is None:
            raise QueryServerNotStarted(annotator_name=self.name)
        query = self.action_server.new_query
        logger.debug(f"self.action_server.new_query: {query}")

        if query:
            self.feedback_message = f"Query: {query}"
            self.get_cas().set(view_name=CASViews.QUERY, value=query)
            self.action_server.start_processing()
            # self.publish_feedback()

            return Status.SUCCESS

        self.feedback_message = "Waiting for query"
        return Status.RUNNING


@dataclass(kw_only=True, eq=False)
class QueryFeedback(BaseAnnotator):
    """
    A test class which simply generates a fixed-string feedback.
    """

    feedback_text: str = ""
    """Feedback text sent to the active query client."""

    def update(self) -> Status:
        """
        Send fixed query feedback and return success.

        Overrides :meth:`BaseAnnotator.update`.
        """
        self.rk_logger.debug(f"{self.__class__.__name__}.update()")
        QueryHandler.send_feedback_str(feedback_str=self.feedback_text)

        return Status.SUCCESS


@dataclass(kw_only=True, eq=False)
class QueryFeedbackAndCount(BaseAnnotator):
    """
    A test class which simply counts up until a fixed number.

    Until this number is reached, a pre-defined status is returned.
    """

    count_until: int = 20
    """Number of updates before the feedback node finishes."""

    return_code: Status = Status.RUNNING
    """Status returned while the feedback counter is still running."""

    current_count: int = field(default=0, init=False, repr=False)
    """The current count."""

    def update(self) -> Status:
        """
        Send counter feedback and return success once the configured count is exceeded.

        Overrides :meth:`BaseAnnotator.update`.
        """
        self.rk_logger.debug(f"{self.__class__.__name__}.update()")
        QueryHandler.send_feedback_str(feedback_str=f"Count: {self.current_count}")
        self.current_count = self.current_count + 1
        if self.current_count > self.count_until:
            self.current_count = 0
            return Status.SUCCESS
        else:
            return self.return_code


@dataclass(kw_only=True, eq=False)
class QueryReply(BaseAnnotator):
    """
    A test class which simply generates an empty Query Answer to check if the Action
    server can reply properly.

    Create a single, empty Object Designator that will be sent to the caller.
    """

    def initialise(self) -> None:
        """
        Initialize reply generator.
        """
        logger.debug(f"{self.__class__.__name__}.initialise()")

    def update(self) -> Status:
        """
        Generate test query response.

        Creates an empty ObjectDesignator with a test pose and adds it to blackboard.

        :return: SUCCESS after generating response
        """
        logger.debug(f"{self.__class__.__name__}.update()")
        result = Query.Result()
        od = ObjectDesignator()

        pose_stamped = PoseStamped()

        # Explicitly cast to float
        pose_stamped.pose.position.x = float(1)
        pose_stamped.pose.position.y = float(2)
        pose_stamped.pose.position.z = float(3)

        pose_stamped.pose.orientation.x = float(0)
        pose_stamped.pose.orientation.y = float(0)
        pose_stamped.pose.orientation.z = float(0)
        pose_stamped.pose.orientation.w = float(1)

        od.pose.append(pose_stamped)
        result.res = [od]

        QueryHandler.send_answer(result=result)

        return Status.SUCCESS


# %% GenerateQueryResult parameters


@dataclass(kw_only=True)
class GenerateQueryResultParameters(AnnotatorParameters):
    """Settings specific to this annotation operation."""

    filter_by_query: bool = False
    """Only return ObjectHypotheses matching requested query attributes."""


# %% GenerateQueryResult descriptor


@dataclass(kw_only=True)
class GenerateQueryResultDescriptor(AnnotatorDescriptor[GenerateQueryResultParameters]):
    """Declarative configuration of :class:`GenerateQueryResult`."""

    parameters: GenerateQueryResultParameters = field(
        default_factory=GenerateQueryResultParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% GenerateQueryResult annotator


@dataclass(kw_only=True, eq=False)
class GenerateQueryResult(BaseAnnotator[GenerateQueryResultDescriptor]):
    """
    This class reads in the annotations done by the previous Annotators and generates
    Object Designators from them.

    These will be placed into the Blackboard so that a running Query Action Server can
    pick the information up and send it as a query reply.
    """

    color_converter: SemanticColor2ODConverter = field(init=False, repr=False)
    """Converts semantic colors into query result properties."""

    class_converter: Classification2ODConverter = field(init=False, repr=False)
    """Converts classifications into query result properties."""

    position_converter: Position2ODConverter = field(init=False, repr=False)
    """Converts positions into query result properties."""

    stamped_position_converter: StampedPosition2ODConverter = field(
        init=False, repr=False
    )
    """Converts stamped positions into query result properties."""

    pose_converter: Pose2ODConverter = field(init=False, repr=False)
    """Converts poses into query result properties."""

    stamped_pose_converter: StampedPose2ODConverter = field(init=False, repr=False)
    """Converts stamped poses into query result properties."""

    shape_converter: Shape2ODConverter = field(init=False, repr=False)
    """Converts shape annotations into query result properties."""

    cuboid_converter: Cuboid2ODConverter = field(init=False, repr=False)
    """Converts cuboid geometry into query result properties."""

    cylinder_converter: Cylinder2ODConverter = field(init=False, repr=False)
    """Converts cylinder geometry into query result properties."""

    sphere_converter: Sphere2ODConverter = field(init=False, repr=False)
    """Converts sphere geometry into query result properties."""

    location_converter: Location2ODConverter = field(init=False, repr=False)
    """Converts locations into query result properties."""

    bounding_box_size_converter: BoundingBox3DForShapeSizeConverter = field(
        init=False, repr=False
    )
    """Converts bounding-box dimensions into query result properties."""

    type_converter: dict[type, Annotation2ODConverter] = field(init=False, repr=False)
    """Conversion of each annotation type into query result properties."""

    query_matcher: ObjectHypothesisQueryMatcher = field(init=False, repr=False)
    """Matches object hypotheses against the active query."""

    def __post_init__(self) -> None:
        """Initialize annotator resources after :meth:`robokudo.annotators.core.BaseAnnotator.__post_init__`."""
        self.rk_logger = logging.getLogger(PACKAGE_NAME)

        self.color_converter = SemanticColor2ODConverter()
        self.class_converter = Classification2ODConverter()
        self.position_converter = Position2ODConverter()
        self.stamped_position_converter = StampedPosition2ODConverter()
        self.pose_converter = Pose2ODConverter()
        self.stamped_pose_converter = StampedPose2ODConverter()
        self.shape_converter = Shape2ODConverter()
        self.cuboid_converter = Cuboid2ODConverter()
        self.cylinder_converter = Cylinder2ODConverter()
        self.sphere_converter = Sphere2ODConverter()
        self.location_converter = Location2ODConverter()
        self.bounding_box_size_converter = BoundingBox3DForShapeSizeConverter()

        self.type_converter = {
            SemanticColor: self.color_converter,
            Classification: self.class_converter,
            PoseAnnotation: self.pose_converter,
            StampedPoseAnnotation: self.stamped_pose_converter,
            PositionAnnotation: self.position_converter,
            StampedPositionAnnotation: self.stamped_position_converter,
            Shape: self.shape_converter,
            Cuboid: self.cuboid_converter,
            Cylinder: self.cylinder_converter,
            Sphere: self.sphere_converter,
            LocationAnnotation: self.location_converter,
            BoundingBox3D: self.bounding_box_size_converter,
            BoundingBox3DAnnotation: self.bounding_box_size_converter,
        }
        self.query_matcher = ObjectHypothesisQueryMatcher()

        super().__post_init__()

    def update(self) -> Status:
        """
        Generate query result from current CAS annotations.

        For each ObjectHypothesis in CAS:
        * Creates ObjectDesignator
        * Adds color information if available
        * Adds classification if available
        * Adds pose information if available
        * Packages into query result

        :return: SUCCESS after generating result
        """
        if QueryHandler.preempt_requested():
            QueryHandler.acknowledge_preempt_request()
            logger.warning("Acknowledge preempt")
            return Status.FAILURE

        cas = self.get_cas()
        annotations = cas.annotations
        object_hypotheses_count = 0
        skipped_object_hypotheses_count = 0
        query_result = []
        result = Query.Result()
        requested_object = None
        if self.descriptor.parameters.filter_by_query and cas.contains(
            view_name=CASViews.QUERY
        ):
            query = cas.get(view_name=CASViews.QUERY)
            requested_object = query.obj

        for annotation in annotations:
            if not isinstance(annotation, ObjectHypothesis):
                continue

            if requested_object is not None and not self.query_matcher.matches(
                object_hypothesis=annotation, requested_object=requested_object
            ):
                skipped_object_hypotheses_count += 1
                continue

            object_designator = ObjectDesignator(uid=annotation.id)

            for oh_annotation in annotation.annotations:
                converter = self.type_converter.get(type(oh_annotation), None)
                if converter is None:
                    logger.warning(
                        f"no converter available for annotation type {type(oh_annotation)}, skipping annotation."
                    )
                    continue
                if not converter.can_convert(annotation=oh_annotation):
                    logger.warning(
                        f"converter for {type(oh_annotation)} available but cannot convert, skipping annotation."
                    )
                    continue

                converter.convert(
                    annotation=oh_annotation,
                    cas=cas,
                    object_designator=object_designator,
                )
                logger.info(
                    f"converted {type(oh_annotation)} on object hypothesis {object_hypotheses_count}"
                )

            query_result.append(object_designator)
            object_hypotheses_count += 1

        result.res = query_result
        QueryHandler.send_answer(result=result)

        self.feedback_message = (
            f"Send result for {object_hypotheses_count} object hypotheses "
            f"({skipped_object_hypotheses_count} filtered by query)"
        )
        return Status.SUCCESS


class QueryResultText(StrEnum):
    """
    The text result of a goal the pipeline did not answer.
    """

    CANCELED = "Canceled"
    """
    The client canceled the goal and the pipeline acknowledged it.
    """

    ABORTED = "Aborted"
    """
    The pipeline raised an error while processing the goal.
    """

    SUPERSEDED = "Superseded by a newer query"
    """
    A newer query arrived before the pipeline offered any result for the goal.
    """


class QueryActionServer(Node):
    """
    ROS action server for handling perception queries.

    Action server that listens for queries and executes them by checking blackboard for
    results generated by QueryAnnotator and QueryReply. A query that arrives while
    another is processed supersedes it.
    """

    def __init__(
        self,
        name: str,
        feedback_instance: Query.Feedback | None = None,
        result_instance: Query.Result | None = None,
        action_type: type = Query,
    ) -> None:
        """
        :param name: The name of the action, served in the ``robokudo`` namespace.
        :param feedback_instance: The feedback message to fill, a new one if ``None``.
        :param result_instance: The result message to fill, a new one if ``None``.
        :param action_type: The action the server serves.
        """
        super().__init__(name, namespace="robokudo")
        self._action_name = name
        """
        Name of the ROS action.
        """
        self._as = ActionServer(
            self,
            action_type,
            self._action_name,
            execute_callback=self.execute_cb,
            goal_callback=self.goal_cb,
            cancel_callback=self.cancel_cb,
        )
        """
        Action server instance.
        """
        self.feedback_instance: Query.Feedback = feedback_instance or Query.Feedback()
        """
        Latest feedback message.
        """
        self.result_instance: Query.Result = result_instance or Query.Result()
        """
        Latest result message.
        """
        self.new_query: Query.Goal | None = None
        """
        Latest received query.
        """
        self.query: Query.Goal | None = None
        """
        Currently processing query.
        """
        self.active_goal: ServerGoalHandle | None = None
        """
        The goal whose query is the current one.
        """
        self.superseded_results: dict[bytes, Query.Result | None] = {}
        """
        The result each superseded goal ends with, by goal ID, ``None`` if it streamed
        none.
        """
        self.reset_bookkeeping_vars()

        self.query_processed_event: Event = Event()
        """
        Event to signal query processing completion.
        """
        self.logger = logging.getLogger(LOGGING_IDENTIFIER_QUERY)

    def reset_bookkeeping_vars(self) -> None:
        """
        Reset internal state variables.

        Clears query state and blackboard variables.
        """
        self.query = None
        self.new_query = None
        self.active_goal = None
        Blackboard().set(BBIdentifier.QUERY_ANSWER, None)
        Blackboard().set(BBIdentifier.QUERY_INTERIM_RESULT, None)
        Blackboard().set(BBIdentifier.QUERY_FEEDBACK, queue.Queue())
        Blackboard().set(BBIdentifier.QUERY_PREEMPT_REQUESTED, False)
        Blackboard().set(BBIdentifier.QUERY_PREEMPT_ACK, False)

    @called_positionally
    def goal_cb(self, goal_request: Query.Goal) -> GoalResponse:
        """
        Accept every goal the action server receives.

        :param goal_request: The received query goal.
        :return: :attr:`GoalResponse.ACCEPT`.
        """
        self.logger.info(f"Received new goal: {goal_request}")
        return GoalResponse.ACCEPT

    @called_positionally
    def cancel_cb(self, goal_handle: ServerGoalHandle) -> CancelResponse:
        """
        Accept a cancel request and ask the running pipeline to preempt the query
        through the
        blackboard entry :attr:`BBIdentifier.QUERY_PREEMPT_REQUESTED`.

        :param goal_handle: Handle of the goal to cancel.
        :return: :attr:`CancelResponse.ACCEPT`.
        """
        self.logger.info(f"Received cancel request:{goal_handle}")
        Blackboard().set(BBIdentifier.QUERY_PREEMPT_REQUESTED, True)
        return CancelResponse.ACCEPT

    def start_processing(self) -> None:
        """
        Start processing new query.

        Tell the ActionServer that we are now starting the execution and it can start
        the monitoring/response process.
        """
        self.logger.info("start_processing called, setting new_query to None.")
        self.new_query = None

    def is_active(self) -> bool:
        """
        Check if query is being processed.

        :return: True if the pipeline took up the current query and has not finished
            it, False otherwise, also while a query waits to be taken up.
        """
        return self.query is not None and self.new_query is None

    def supersede_active_goal(self) -> None:
        """
        Set aside the result the active goal, if any, ends with, which is the result the
        pipeline offered it last.
        """
        if self.active_goal is None:
            return
        blackboard = Blackboard()
        self.superseded_results[bytes(self.active_goal.goal_id.uuid)] = blackboard.get(
            BBIdentifier.QUERY_INTERIM_RESULT
        )
        blackboard.set(BBIdentifier.QUERY_INTERIM_RESULT, None)

    def end_superseded_goal(self, *, goal_handle: ServerGoalHandle) -> Query.Result:
        """
        Succeed a superseded goal with the result set aside for it, or abort it if the
        pipeline offered it none.

        :param goal_handle: The superseded goal.
        :return: The result the goal ends with.
        """
        result = self.superseded_results.pop(bytes(goal_handle.goal_id.uuid), None)
        if result is None:
            goal_handle.abort()
            return Query.Result(text_result=QueryResultText.SUPERSEDED)
        goal_handle.succeed()
        return result

    @called_positionally
    async def execute_cb(self, goal_handle: ServerGoalHandle) -> Query.Result | None:
        """
        Action server execution callback.

        Makes the goal's query the current one, superseding the active goal, and ends
        the goal once the pipeline answers, cancels or aborts it, or a newer query
        supersedes it.

        :param goal_handle: Query goal from client
        :return: The result the goal ends with.
        """
        self.logger.info(f"Received query: {goal_handle.request}")
        self.supersede_active_goal()
        self.active_goal = goal_handle
        self.new_query = goal_handle.request
        self.query = goal_handle.request

        feedback_queue = Blackboard().get(BBIdentifier.QUERY_FEEDBACK)

        while rclpy.ok():
            time.sleep(1.0 / 50.0)

            if goal_handle is not self.active_goal:
                self.logger.info("Goal superseded by a newer query.")
                return self.end_superseded_goal(goal_handle=goal_handle)

            # At least one node in the Tree has to acknowledge the preempt request. This allows the tree
            # to properly shutdown.
            preempt_acknowledge = Blackboard().get(BBIdentifier.QUERY_PREEMPT_ACK)
            if goal_handle.is_cancel_requested and preempt_acknowledge:
                self.logger.info(
                    "Goal cancel acknowledged by the perception pipeline tree."
                )
                goal_handle.canceled()
                self.reset_bookkeeping_vars()
                return Query.Result(text_result=QueryResultText.CANCELED)

            if has_blackboard_exception():
                exception_text = str(get_blackboard_exception())
                self.logger.error(f"Aborting due to error: {exception_text}")
                clear_blackboard_exception()
                goal_handle.abort()
                self.reset_bookkeeping_vars()
                return Query.Result(text_result=QueryResultText.ABORTED)

            if not feedback_queue.empty():
                feedback_msg = feedback_queue.get_nowait()
                if isinstance(feedback_msg, Query.Feedback):
                    self.feedback_instance.feedback = feedback_msg.feedback
                    goal_handle.publish_feedback(self.feedback_instance)
                    self.logger.info(
                        f"Published feedback: {self.feedback_instance.feedback}"
                    )

            answer = Blackboard().get(BBIdentifier.QUERY_ANSWER)
            if answer is not None:
                goal_handle.succeed()
                self.logger.info(f"Send: {answer}")
                self.reset_bookkeeping_vars()
                return answer

        goal_handle.abort()
        return None

    def destroy(self) -> None:
        """
        Destroy the action server and its ROS node.
        """
        self._as.destroy()
        super().destroy_node()
