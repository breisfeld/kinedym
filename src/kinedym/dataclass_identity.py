"""Dataclass fields that participate in serialized identities.

A field added after identities were first published can carry
``OMIT_WHEN_DEFAULT`` metadata. Serializers then leave it out while it holds
its default, so existing cache keys, checkpoint identities and IR JSON stay
byte-identical, and only explicitly changed values become visible.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import MISSING, Field, fields
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

OMIT_WHEN_DEFAULT = MappingProxyType({"omit_when_default": True})


def identity_fields(value: DataclassInstance) -> Iterator[Field[object]]:
    """Yield ``value``'s dataclass fields, skipping defaulted late additions."""
    for item in fields(value):
        if item.metadata.get("omit_when_default"):
            if item.default is MISSING:
                raise TypeError(f"{item.name} needs a plain default to be omitted")
            if getattr(value, item.name) == item.default:
                continue
        yield item
