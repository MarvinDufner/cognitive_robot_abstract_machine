"""
A generic class one of whose annotations cannot be resolved, because it names a type of
a module that is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING, Generic, TypeVar

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

if TYPE_CHECKING:
    from uninstalled_label_package import Label

ContentType = TypeVar("ContentType")
"""
The type of what a container holds.
"""

Shelf = list[ContentType]
"""
Contents side by side, an alias whose name does not mention its type parameter.
"""


@dataclass(kw_only=True)
class LabelledContainer(Generic[ContentType], SubClassSafeGeneric):
    """
    A container whose contents are typed by a type parameter and whose label is not.
    """

    label: Label | None = None
    """
    The annotation that cannot be resolved.
    """

    content: ContentType
    """
    An annotation that is the type parameter.
    """

    shelf: Shelf = field(default_factory=list)
    """
    An annotation that mentions the type parameter only through an alias.
    """


@dataclass(kw_only=True)
class LabelledNumberContainer(LabelledContainer[int]):
    """
    Binds the type parameter in the module of the unresolvable annotation.
    """
