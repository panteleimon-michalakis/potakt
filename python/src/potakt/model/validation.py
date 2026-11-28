"""Validation issues, their conversion from Pydantic errors and data-level checks (ADR-0004)."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, cast
from zoneinfo import ZoneInfo

from pydantic import ValidationError
from pydantic_core import ErrorDetails

from potakt.model.catalog import (
    Apart,
    AttributeRef,
    Constraint,
    MaxPerPeriod,
    MinPerPeriod,
    RequiresAttribute,
    Stability,
    Together,
    Unavailable,
)
from potakt.model.common import (
    CUSTOM_ERROR_TYPE,
    DERIVED_TASK_ATTRIBUTES,
    SOFT_RULE_NEEDS_WEIGHT,
    WEIGHT_ONLY_ON_SOFT_RULES,
    Loc,
    Measure,
    Scalar,
    above_limit_maximum,
    check_whole_minutes,
    is_whole,
    show_number,
)
from potakt.model.data import (
    ColumnType,
    ProblemInstance,
    Resource,
    Task,
    TimeWindow,
    local_time_exists,
)
from potakt.model.decision_model import DecisionModel
from potakt.model.lookalike import lookalike_hint
from potakt.model.scope import in_scope
from potakt.model.solution import Solution

MAX_TASK_MINUTES = 24 * 60
# Error types whose location names a field of the document even when it is absent there.
_ABSENT_FIELD_ERRORS = frozenset({"missing", CUSTOM_ERROR_TYPE})


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One problem in a Decision Model: a JSON pointer into the DM and a readable message."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


# The parsing step that failed, which the JSON parser names on every error it raises.
ParseStage = Literal["json", "schema", "rule"]


class DecisionModelError(Exception):
    """Raised when a DM, its data or a solution cannot be loaded; carries every issue found.

    ``stage`` names the parsing step that failed when the JSON parser raised it: ``"json"`` (not
    a JSON object, including Pydantic's own ``json_invalid``), ``"schema"`` (any other Pydantic
    error type) or ``"rule"`` (one of our validators, or our rule's wording for a constraint's own
    ``weight``, ``rule_weight_message``); ``None`` otherwise.
    """

    def __init__(
        self, issues: Iterable[ValidationIssue], *, stage: ParseStage | None = None
    ) -> None:
        self.issues: tuple[ValidationIssue, ...] = tuple(issues)
        self.stage: ParseStage | None = stage
        super().__init__("\n".join(str(issue) for issue in self.issues))


def json_pointer(parts: Iterable[str | int]) -> str:
    """Render path segments as an RFC 6901 JSON pointer ("/" for the document root)."""
    escaped = [str(part).replace("~", "~0").replace("/", "~1") for part in parts]
    return "/" + "/".join(escaped)


def issue_at(loc: Loc, message: str) -> ValidationIssue:
    return ValidationIssue(json_pointer(loc), message)


# --- structural issues from Pydantic ---------------------------------------------------------


def issues_from_pydantic(error: ValidationError, document: object) -> list[ValidationIssue]:
    """Convert Pydantic errors into issues whose paths point into ``document``.

    Pydantic locations also contain union tags (the ``template`` of a constraint) and union
    member names; walking the input document drops those so the path is a real JSON pointer.
    Messages of errors that land on the same path (alternatives of a union) are merged; when a
    bound is broken there, the int member's "valid integer" error is noise and is dropped.
    """
    merged: dict[str, list[ErrorDetails]] = {}
    for detail in error.errors(include_url=False):
        parts = _document_path(detail["loc"], detail["type"], document)
        merged.setdefault(json_pointer(parts), []).append(detail)
    issues: list[ValidationIssue] = []
    for path, details in merged.items():
        bounded = any(detail["type"] in _BOUND_WORDS for detail in details)
        messages: list[str] = []
        for detail in details:
            if bounded and detail["type"] == "int_type":
                continue
            message = _message(detail, path)
            if message not in messages:
                messages.append(message)
        issues.append(ValidationIssue(path, "; ".join(messages)))
    return issues


# Pydantic reports these before any validator runs: a soft-only template without ``weight`` and
# ``weight`` on a hard-only template (``coverage``). They apply only to a constraint's own field,
# located as ("constraints", index, template tag, "weight"); a ``weight`` anywhere else keeps
# Pydantic's message.
_WEIGHT_MESSAGES = {
    "missing": SOFT_RULE_NEEDS_WEIGHT,
    "extra_forbidden": WEIGHT_ONLY_ON_SOFT_RULES,
}


# Broken bounds, inclusive (``ge``/``le``) and strict (``gt``/``lt``), name the field, the value
# and the bound (ADR-0006 §6): (ctx key, wording for numbers, wording for dates).
_BOUND_WORDS = {
    "greater_than_equal": ("ge", "is below the minimum of", "is before the minimum of"),
    "less_than_equal": ("le", "is above the maximum of", "is after the maximum of"),
    "greater_than": ("gt", "must be greater than", "must be after"),
    "less_than": ("lt", "must be less than", "must be before"),
}


def rule_weight_message(detail: ErrorDetails) -> str | None:
    """Our rule's wording for a Pydantic error on a constraint's own ``weight`` (a soft-only
    template without it, a hard-only template with it); ``None`` for any other error."""
    loc = detail["loc"]
    own_weight = len(loc) == 4 and loc[0] == "constraints" and loc[3] == "weight"
    return _WEIGHT_MESSAGES.get(detail["type"]) if own_weight else None


def _message(detail: ErrorDetails, path: str) -> str:
    """The issue message: Pydantic's, except the domain wording for a rule's ``weight`` and for
    broken bounds."""
    weight_message = rule_weight_message(detail)
    if weight_message is not None:
        return weight_message
    error_type = detail["type"]
    words = _BOUND_WORDS.get(error_type)
    field = path.rsplit("/", 1)[-1]
    if words is not None and field and not field.isdigit():
        key, number_words, date_words = words
        bound = (detail.get("ctx") or {})[key]
        wording = date_words if isinstance(bound, str) else number_words
        return f"{field} {show_number(detail['input'])} {wording} {show_number(bound)}"
    return detail["msg"]


def _document_path(loc: Loc, error_type: str, document: object) -> list[str | int]:
    parts: list[str | int] = []
    node: object = document
    for position, item in enumerate(loc):
        is_last = position == len(loc) - 1
        if isinstance(node, dict):
            mapping = cast("dict[str, Any]", node)
            if isinstance(item, str) and item in mapping:
                parts.append(item)
                node = mapping[item]
            elif mapping.get("template") == item:
                continue  # discriminated-union tag
            elif is_last and error_type in _ABSENT_FIELD_ERRORS:
                parts.append(item)  # a required field that is absent from the document
                node = None
        elif isinstance(node, list) and isinstance(item, int):
            items = cast("list[Any]", node)
            if 0 <= item < len(items):
                parts.append(item)
                node = items[item]
        # Anything else is an internal marker (union member, validator name): not in the document.
    return parts


# --- data-level validation -------------------------------------------------------------------


def validate_data(dm: DecisionModel, instance: ProblemInstance) -> list[ValidationIssue]:
    """Data-level checks of a loaded instance against its DM (ADR-0004, level 2).

    There is at least one resource and one task, ids are unique, task times are valid and start
    inside the horizon, and every attribute, resource id and task id referenced by scopes and
    parameters exists in the data.
    """
    resources, tasks = dm.data.resources, dm.data.tasks
    issues = [
        issue_at(
            ("data", f"{kind}s", "source"),
            f"{source} contains no {kind}s; at least one is required",
        )
        for kind, source, items in (
            ("resource", resources.source, instance.resources),
            ("task", tasks.source, instance.tasks),
        )
        if not items
    ]
    issues += _duplicate_ids("resource", resources.source, [r.id for r in instance.resources])
    issues += _duplicate_ids("task", tasks.source, [t.id for t in instance.tasks])
    for task in instance.tasks:
        issues += _task_time_issues(dm, task)
    references = _References(
        zone=dm.zone,
        timezone=dm.timezone,
        resource_ids=frozenset(r.id for r in instance.resources),
        task_ids=frozenset(t.id for t in instance.tasks),
        resource_attributes=frozenset(resources.attributes),
        task_attributes=frozenset(tasks.attributes),
        resource_types={name: binding.type for name, binding in resources.attributes.items()},
    )
    for index, rule in enumerate(dm.constraints):
        issues += references.check(("constraints", index), rule, instance)
    return issues


def _duplicate_ids(kind: str, source: str, ids: list[str]) -> list[ValidationIssue]:
    seen: set[str] = set()
    reported: set[str] = set()
    issues: list[ValidationIssue] = []
    for item_id in ids:
        if item_id in seen and item_id not in reported:
            message = f"duplicate {kind} id {item_id!r} in {source}"
            issues.append(issue_at(("data", f"{kind}s", "id"), message))
            reported.add(item_id)
        seen.add(item_id)
    return issues


def _format_time(value: datetime) -> str:
    return value.isoformat(timespec="minutes")


def _dst_gap(label: str, value: datetime, timezone: str) -> str:
    return f"{label}: local time {_format_time(value)} does not exist in {timezone} (DST change)"


def _task_time_issues(dm: DecisionModel, task: Task) -> list[ValidationIssue]:
    zone, label = dm.zone, f"task {task.id!r}"
    issues = [
        issue_at(("data", "tasks", field), _dst_gap(label, value, dm.timezone))
        for field, value in (("start", task.start), ("end", task.end))
        if not local_time_exists(value, zone)
    ]
    if issues:
        return issues
    minutes = task.duration_minutes(zone)
    if minutes <= 0:
        start, end = _format_time(task.start), _format_time(task.end)
        message = f"{label}: end {end} must be after start {start}"
        issues.append(issue_at(("data", "tasks", "end"), message))
    elif minutes > MAX_TASK_MINUTES:
        message = f"{label}: lasts {minutes / 60:g} h, more than the maximum of 24 h"
        issues.append(issue_at(("data", "tasks", "end"), message))
    day, horizon = task.start.date(), dm.horizon
    if not horizon.start <= day <= horizon.end:
        message = f"{label}: starts on {day}, outside the horizon {horizon.start} to {horizon.end}"
        issues.append(issue_at(("data", "tasks", "start"), message))
    return issues


def _unknown_attribute(kind: str, name: str, known: frozenset[str]) -> str:
    return f"unknown {kind} attribute {name!r}; known: {', '.join(sorted(known))}"


def _limit_value_problem(resource: Resource, name: str, measure: Measure) -> str | None:
    """Why a resource's own limit is unusable, or ``None``: the rules of literal limits apply."""
    value = resource.attributes.get(name)
    if value is None:
        return (
            f"resource {resource.id!r} has no {name}; "
            "every resource in the rule's scope needs a limit value"
        )
    if isinstance(value, bool) or not isinstance(value, int | float):
        return f"resource {resource.id!r}: {name} {value!r} is not a number"
    shown = show_number(value)
    if value < 0:
        return f"resource {resource.id!r}: {name} {shown} is negative; a limit must be at least 0"
    above = above_limit_maximum(value, measure)  # before any arithmetic (ADR-0006 §6)
    if above is not None:
        return f"resource {resource.id!r}: {name} {above}"
    if measure == "count" and not is_whole(value):
        return f"resource {resource.id!r}: {name} {shown} is not a whole number (measure 'count')"
    if measure == "hours":
        try:
            check_whole_minutes(value)
        except ValueError as error:
            return f"resource {resource.id!r}: {name} {error}"
    return None


@dataclass(frozen=True)
class _References:
    """What scopes and parameters may refer to in one loaded instance."""

    zone: ZoneInfo
    timezone: str
    resource_ids: frozenset[str]
    task_ids: frozenset[str]
    resource_attributes: frozenset[str]
    task_attributes: frozenset[str]
    resource_types: Mapping[str, ColumnType]

    def check(
        self, base: Loc, rule: Constraint, instance: ProblemInstance
    ) -> list[ValidationIssue]:
        issues = self._scope(base, rule)
        params: Loc = (*base, "params")
        match rule:
            case RequiresAttribute():
                issues += self._attribute(
                    (*params, "task_attribute"), "task", rule.params.task_attribute
                )
                issues += self._attribute(
                    (*params, "resource_attribute"), "resource", rule.params.resource_attribute
                )
            case Together() | Apart():
                for k, resource_id in enumerate(rule.params.resource_ids):
                    issues += self._resource((*params, "resource_ids", k), resource_id)
            case Stability():
                for k, assignment in enumerate(rule.params.baseline):
                    entry: Loc = (*params, "baseline", k)
                    issues += self._task((*entry, "task_id"), assignment.task_id)
                    issues += self._resource((*entry, "resource_id"), assignment.resource_id)
            case Unavailable():
                issues += self._windows(params, rule, instance)
            case MaxPerPeriod() | MinPerPeriod():
                issues += self._per_resource_limits(params, rule, instance)
            case _:
                pass
        return issues

    def _per_resource_limits(
        self, params: Loc, rule: MaxPerPeriod | MinPerPeriod, instance: ProblemInstance
    ) -> list[ValidationIssue]:
        """A limit read from a numeric attribute that every in-scope resource has (ADR-0006 §5)."""
        limit = rule.params.limit
        if not isinstance(limit, AttributeRef):
            return []
        name, loc = limit.attribute, (*params, "limit", "attribute")
        column_type = self.resource_types.get(name)
        if column_type is None:
            return [issue_at(loc, _unknown_attribute("resource", name, self.resource_attributes))]
        if column_type not in ("int", "float"):
            message = (
                f"limit attribute {name!r} is bound as {column_type!r}; "
                "it must be bound as 'int' or 'float'"
            )
            return [issue_at(loc, message)]
        return [
            issue_at((*params, "limit"), problem)
            for resource in instance.resources
            if in_scope(rule.scope.resources, {**resource.attributes, "id": resource.id})
            and (problem := _limit_value_problem(resource, name, rule.params.measure)) is not None
        ]

    def _scope(self, base: Loc, rule: Constraint) -> list[ValidationIssue]:
        resource_known = self.resource_attributes | {"id"}
        task_known = self.task_attributes | DERIVED_TASK_ATTRIBUTES | {"id"}
        issues: list[ValidationIssue] = []
        for kind, conditions, known in (
            ("resource", rule.scope.resources, resource_known),
            ("task", rule.scope.tasks, task_known),
        ):
            for j, condition in enumerate(conditions):
                if condition.attribute not in known:
                    loc: Loc = (*base, "scope", f"{kind}s", j, "attribute")
                    message = _unknown_attribute(kind, condition.attribute, known)
                    issues.append(issue_at(loc, message))
                if condition.attribute == "id" and condition.op not in ("gte", "lte"):
                    at: Loc = (*base, "scope", f"{kind}s", j, "value")
                    value = condition.value
                    if isinstance(value, list):
                        for k, item in enumerate(value):
                            issues += self._scope_id((*at, k), kind, item)
                    else:
                        issues += self._scope_id(at, kind, value)
        return issues

    def _scope_id(self, loc: Loc, kind: str, value: Scalar) -> list[ValidationIssue]:
        """A value of a condition on ``id`` names a data id of its kind (ADR-0008 D2 amendment
        of 2026-11-28); the look-alike hint of D9 applies."""
        known = self.resource_ids if kind == "resource" else self.task_ids
        if isinstance(value, str) and value in known:
            return []
        hint = lookalike_hint(value, known) if isinstance(value, str) else ""
        return [issue_at(loc, f"unknown {kind} id {value!r} in a scope condition{hint}")]

    def _attribute(self, loc: Loc, kind: str, name: str) -> list[ValidationIssue]:
        known = self.task_attributes if kind == "task" else self.resource_attributes
        return [] if name in known else [issue_at(loc, _unknown_attribute(kind, name, known))]

    def _resource(self, loc: Loc, resource_id: str, where: str = "") -> list[ValidationIssue]:
        if resource_id in self.resource_ids:
            return []
        hint = lookalike_hint(resource_id, self.resource_ids)  # ADR-0008 D9
        return [issue_at(loc, f"unknown resource id {resource_id!r}{where}{hint}")]

    def _task(self, loc: Loc, task_id: str) -> list[ValidationIssue]:
        if task_id in self.task_ids:
            return []
        hint = lookalike_hint(task_id, self.task_ids)
        return [issue_at(loc, f"unknown task id {task_id!r}{hint}")]

    def _windows(
        self, params: Loc, rule: Unavailable, instance: ProblemInstance
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        inline = rule.params.windows
        for k, window in enumerate(inline):
            loc: Loc = (*params, "windows", k)
            issues += self._resource((*loc, "resource_id"), window.resource_id)
            issues += self._window_times(loc, window, f"window of {window.resource_id!r}")
        source = rule.params.source
        if source is not None:
            # ProblemInstance.windows lists the inline windows first, then the CSV ones.
            for window in instance.windows.get(rule.id, ())[len(inline) :]:
                loc = (*params, "source")
                where = f" in {source.source}"
                issues += self._resource((*loc, "resource_id"), window.resource_id, where)
                label = f"window of {window.resource_id!r}{where}"
                issues += self._window_times(loc, window, label)
        return issues

    def _window_times(self, loc: Loc, window: TimeWindow, label: str) -> list[ValidationIssue]:
        return [
            issue_at((*loc, field), _dst_gap(label, value, self.timezone))
            for field, value in (("start", window.start), ("end", window.end))
            if not local_time_exists(value, self.zone)
        ]


# --- solutions -------------------------------------------------------------------------------


def validate_solution(
    dm: DecisionModel, instance: ProblemInstance, solution: Solution
) -> list[ValidationIssue]:
    """Data-level checks of a solution against its DM and loaded instance.

    The solution names this model id and version, and every task and resource id exists.
    Unassigned tasks are allowed: ``coverage`` scores them. Paths point into the solution.
    """
    issues: list[ValidationIssue] = []
    if solution.model_id != dm.id:
        message = f"solution is for model {solution.model_id!r}, not {dm.id!r}"
        issues.append(issue_at(("model_id",), message))
    if solution.model_version != dm.version:
        message = f"solution is for model version {solution.model_version}, not {dm.version}"
        issues.append(issue_at(("model_version",), message))
    task_ids = {task.id for task in instance.tasks}
    resource_ids = {resource.id for resource in instance.resources}
    for index, assignment in enumerate(solution.assignments):
        if assignment.task_id not in task_ids:
            loc: Loc = ("assignments", index, "task_id")
            hint = lookalike_hint(assignment.task_id, task_ids)  # ADR-0008 D9
            issues.append(issue_at(loc, f"unknown task id {assignment.task_id!r}{hint}"))
        if assignment.resource_id not in resource_ids:
            loc = ("assignments", index, "resource_id")
            hint = lookalike_hint(assignment.resource_id, resource_ids)
            issues.append(issue_at(loc, f"unknown resource id {assignment.resource_id!r}{hint}"))
    return issues
