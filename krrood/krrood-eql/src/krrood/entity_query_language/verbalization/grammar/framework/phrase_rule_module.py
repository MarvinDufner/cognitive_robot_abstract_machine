"""
Modules of phrase rules that lie outside the grammar package.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from krrood.patterns.classproperty import classproperty


class PhraseRuleModule(ABC):
    """
    Declares a module of phrase rules for constructs defined outside the grammar
    package.

    The declared module joins the grammar when a verbalization asks for its rules, so
    declaring it next to the constructs does not load the grammar.
    """

    @classproperty
    @abstractmethod
    def module_name(cls) -> str:
        """
        :return: The full dotted name of the module defining the rules.
        """
