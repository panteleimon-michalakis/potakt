"""Shared types of the Decision Model: base model, enumerations, provenance and scopes."""

import math
import re
from collections.abc import Sequence
from typing import Literal, NoReturn, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_core import InitErrorDetails, PydanticCustomError, ValidationError

Hardness = Literal["hard", "soft"]
ConstraintStatus = Literal["proposed", "confirmed"]
ProvenanceKind = Literal["utterance", "data", "assumption", "default"]
ConditionOp = Literal["eq", "ne", "in", "not_in", "contains", "gte", "lte"]
Measure = Literal["count", "hours"]
Period = Literal["day", "week", "horizon"]

Scalar = str | int | float | bool
AttributeValue = Scalar | list[str]
Loc = tuple[str | int, ...]

DERIVED_TASK_ATTRIBUTES = frozenset({"weekday", "start_hour", "duration_hours", "date"})
RESERVED_ATTRIBUTE_NAMES = frozenset({"id", "start", "end", "demand"}) | DERIVED_TASK_ATTRIBUTES
ATTRIBUTE_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
CUSTOM_ERROR_TYPE = "decision_model"
SOFT_RULE_NEEDS_WEIGHT = "a soft rule needs a weight (integer ≥ 1)"
WEIGHT_ONLY_ON_SOFT_RULES = "weight is only allowed on soft rules"

# Bounds of numeric values (ADR-0006 §6): far beyond any real plan, and far from overflow.
MAX_WEIGHT = 10_000
MAX_HOURS = 8_784  # 366 days x 24 h
MAX_COUNT = 100_000
MAX_DAYS = 366
MAX_DEMAND = 10_000


def show_number(value: object) -> str:
    """A number as messages show it: ints exactly, integral floats without ``.0``."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    return str(value)


def above_limit_maximum(value: float, measure: Measure) -> str | None:
    """``"<value> … is above the maximum of …"`` if a period limit exceeds the bound of its
    measure (ADR-0006 §6), else ``None``. Compares only, so it never overflows."""
    if measure == "hours" and value > MAX_HOURS:
        return f"{show_number(value)} hours is above the maximum of {MAX_HOURS} (366 days)"
    if measure == "count" and value > MAX_COUNT:
        return f"{show_number(value)} is above the maximum of {MAX_COUNT}"
    return None


class StrictModel(BaseModel):
    """Base for all DM types: strict types, no unknown fields, finite numbers (ADR-0004)."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


def custom_error(message: str) -> PydanticCustomError:
    """A validation error whose message is taken literally (no template expansion)."""
    return PydanticCustomError(CUSTOM_ERROR_TYPE, "{message}", {"message": message})


def raise_errors(title: str, errors: Sequence[tuple[Loc, str]]) -> NoReturn:
    """Raise one ``ValidationError`` carrying several located errors.

    Locations are relative to the model being validated; Pydantic prefixes them when the model
    is nested, so cross-field checks can point at the exact offending field.
    """
    details = [
        InitErrorDetails(type=custom_error(message), loc=loc, input=None) for loc, message in errors
    ]
    raise ValidationError.from_exception_data(title, details)


def is_whole(number: float) -> bool:
    """An ``int``, or a ``float`` without a fractional part; exact for integers of any size."""
    return isinstance(number, int) or number.is_integer()


def check_whole_minutes(hours: float) -> float:
    """Reject hour values that are not a whole number of minutes (e.g. 7.501).

    Whole hours of any size qualify; a float whose minutes overflow is reported, not raised as an
    ``OverflowError`` (which Pydantic would let escape as a traceback).
    """
    if isinstance(hours, int):
        return hours
    minutes = hours * 60
    if not math.isfinite(minutes):
        raise custom_error(f"{hours} hours is too large")
    if not math.isclose(minutes, round(minutes), abs_tol=1e-6):
        raise custom_error(f"{hours} hours is not a whole number of minutes")
    return hours


class Provenance(StrictModel):
    """Where a rule came from: a user utterance, a data column, an assumption or a default."""

    # TASK-005e1: the schema shows the rules of ``_check_required_details`` (ADR-0008 D2).
    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {"properties": {"kind": {"const": "utterance"}}},
                    "then": {"required": ["quote"], "properties": {"quote": {"type": "string"}}},
                },
                {
                    "if": {"properties": {"kind": {"const": "data"}}},
                    "then": {"required": ["source"], "properties": {"source": {"type": "string"}}},
                },
            ]
        }
    )

    kind: ProvenanceKind
    turn_id: str | None = Field(default=None, min_length=1)
    quote: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Required when `kind` is `utterance`: the words of the request the rule comes from."
        ),
    )
    source: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Required when `kind` is `data`: where in the data the rule comes from (free text, "
            "e.g. a file and a column)."
        ),
    )

    @model_validator(mode="after")
    def _check_required_details(self) -> Self:
        if self.kind == "utterance" and self.quote is None:
            raise_errors("Provenance", [(("quote",), "quote is required when kind is 'utterance'")])
        if self.kind == "data" and self.source is None:
            raise_errors("Provenance", [(("source",), "source is required when kind is 'data'")])
        return self


class Condition(StrictModel):
    """One filter ``{attribute, op, value}``; the conditions of a scope are combined with AND."""

    # TASK-005e1: the value shape of each ``op`` (``_check_value_shape``) as schema keywords.
    model_config = ConfigDict(
        json_schema_extra={
            "allOf": [
                {
                    "if": {"properties": {"op": {"enum": ["in", "not_in"]}}},
                    "then": {"properties": {"value": {"type": "array"}}},
                },
                {
                    "if": {"properties": {"op": {"const": "contains"}}},
                    "then": {"properties": {"value": {"not": {"type": "array"}}}},
                },
                {
                    "if": {"properties": {"op": {"enum": ["gte", "lte"]}}},
                    "then": {"properties": {"value": {"type": ["number", "string"]}}},
                },
            ]
        }
    )

    attribute: str = Field(
        min_length=1,
        description=(
            "`id`, or the name of an attribute bound under `data.resources.attributes` (in "
            "resource conditions) or `data.tasks.attributes` (in task conditions). Task "
            "conditions may also use the derived attributes of each task's local start: "
            "`weekday` (`mon`, `tue`, `wed`, `thu`, `fri`, `sat`, `sun`), `start_hour` (an "
            "integer 0\N{EN DASH}23), `duration_hours` (a number) and `date` (`YYYY-MM-DD`). A "
            "condition on an attribute that a resource or task has no value for never holds, "
            "also with `ne` and `not_in`."
        ),
    )
    op: ConditionOp
    value: AttributeValue = Field(
        description=(
            "A list for `in` and `not_in`; a single value (not a list) for `contains`, which "
            "holds when a `list` attribute contains it; a number or a string for `gte` and "
            "`lte`. In a condition on `id` with any `op` but `gte` and `lte`, every value is an "
            "id exactly as the data writes it: a resource id in resource conditions, a task id "
            "in task conditions; any other value makes the model invalid."
        )
    )

    @model_validator(mode="after")
    def _check_value_shape(self) -> Self:
        value = self.value
        problem: str | None = None
        if self.op in ("in", "not_in"):
            if not isinstance(value, list):
                problem = "a list"
        elif self.op == "contains":
            if isinstance(value, list):
                problem = "a single value"
        elif self.op in ("gte", "lte") and (isinstance(value, bool | list)):
            problem = "a number or a string"
        if problem is not None:
            raise_errors("Condition", [(("value",), f"value must be {problem} for op {self.op!r}")])
        return self


class Scope(StrictModel):
    """Which resources and tasks a rule applies to; an empty list means all."""

    resources: list[Condition] = Field(default_factory=list[Condition])
    tasks: list[Condition] = Field(default_factory=list[Condition])
