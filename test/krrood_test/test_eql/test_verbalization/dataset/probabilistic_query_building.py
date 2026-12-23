"""
Builds a probabilistic query without saying it, so a fresh interpreter can report what
building loads.
"""

from __future__ import annotations

from krrood.entity_query_language.factories import a, distribution_of
from krrood.entity_query_language.verbalization._example_domain import Robot

distribution_of(a(Robot)(name="R2"))
