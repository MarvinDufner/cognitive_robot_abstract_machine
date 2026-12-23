"""
A grammar rule in a module that a phrase rule module declares, so nothing else needs to
import it.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.verbalization.fragments.base import (
    VerbalizationFragment,
)
from krrood.entity_query_language.verbalization.grammar.framework.phrase_rule import (
    PhraseRule,
    RuleContext,
)

# %% construct and its rule


@dataclass(kw_only=True)
class ConstructWithDeclaredRule:
    """
    A construct whose rule only its declaration leads to.
    """


class DeclaredRule(PhraseRule):
    """
    The rule for :class:`ConstructWithDeclaredRule`.
    """

    construct = ConstructWithDeclaredRule

    def build(
        self, *, node: ConstructWithDeclaredRule, context: RuleContext
    ) -> VerbalizationFragment:
        raise NotImplementedError
