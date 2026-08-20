"""Pydantic schemas for LLM structured output."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ClassifiedItem(BaseModel):
    index: int
    group_key: str
    phenomenon_group: str
    sub_group_key: str
    sub_phenomenon_group: str


class ClassificationBatch(BaseModel):
    """Root object for structured output — `with_structured_output` needs a
    single schema, not a bare list, so a batch call returns one of these."""

    items: list[ClassifiedItem] = Field(default_factory=list)


class KeyMerge(BaseModel):
    duplicate_key: str
    canonical_key: str
    canonical_description: str


class MergeBatch(BaseModel):
    merges: list[KeyMerge] = Field(default_factory=list)
