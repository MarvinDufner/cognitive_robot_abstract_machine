"""
The base of everything that communicates over a ROS 2 node.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import rclpy
from rclpy.node import Node
from rclpy.subscription import Subscription
from typing_extensions import Any

from semantic_digital_twin.input_synchronization import InputReceiver

# %% the node everything talks over


@dataclass(eq=False, kw_only=True)
class HasROS2Node:
    """
    Base class for everything that communicates over a ROS2 node.
    """

    node: Node = field(kw_only=True)
    """
    The node the communication happens on.
    """


# %% a node read on demand


@dataclass(kw_only=True)
class PolledNode(InputReceiver):
    """
    A node beside another one that no executor spins, so its subscriptions receive only
    when :meth:`receive_pending_messages` is called. A loop that needs only the latest
    messages of each cycle then never competes with a thread receiving all the others:
    until it asks, each subscription keeps as many as its queue holds.
    """

    owner: Node
    """
    The node this one stands beside, whose name, namespace and context it takes.
    """

    name_suffix: str
    """
    What follows the name of :attr:`owner` in the name of :attr:`node`.
    """

    node: Node = field(init=False)
    """
    The node to subscribe on.
    """

    _receiving_thread: ThreadPoolExecutor = field(init=False, repr=False)
    """
    Receives while the caller waits: an interrupt of the main thread that arrives while
    ``rclpy`` unpacks a message there is lost.
    """

    def __post_init__(self) -> None:
        """
        Create :attr:`node` beside :attr:`owner`.
        """
        self._receiving_thread = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=self.name_suffix
        )
        self.node = rclpy.create_node(
            f"{self.owner.get_name()}_{self.name_suffix}",
            context=self.owner.context,
            namespace=self.owner.get_namespace(),
            start_parameter_services=False,
            enable_rosout=False,
        )

    def receive_pending_messages(self) -> None:
        self._receiving_thread.submit(self._hand_over_queued_messages).result()

    def _hand_over_queued_messages(self) -> None:
        """
        Give every subscription of :attr:`node` the messages in its queue.
        """
        for subscription in list(self.node.subscriptions):
            with subscription.handle:
                taken = self._take_queued_messages(subscription=subscription)
            for message in taken:
                subscription.callback(message)

    @staticmethod
    def _take_queued_messages(*, subscription: Subscription) -> list[Any]:
        """
        :param subscription: A subscription of :attr:`node`.
        :return: The messages in its queue, oldest first, but no more than the queue
            holds, so a fast publisher cannot keep the caller here.
        """
        messages = []
        for _ in range(max(1, subscription.qos_profile.depth)):
            message_and_info = subscription.handle.take_message(
                subscription.msg_type, subscription.raw
            )
            if message_and_info is None:
                break
            messages.append(message_and_info[0])
        return messages

    def destroy(self) -> None:
        """
        Destroy the node with everything created on it, once it no longer receives.
        """
        self._receiving_thread.shutdown()
        self.node.destroy_node()
