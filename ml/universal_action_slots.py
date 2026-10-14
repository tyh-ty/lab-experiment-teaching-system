"""Shared six-slot mapping for experiments with arbitrary step counts.

The browser model always emits six ordered action slots.  An experiment may
have fewer or more than six human-readable steps, so both the browser and the
training tools must use the same deterministic grouping rule.
"""

from __future__ import annotations

from dataclasses import dataclass


MODEL_ACTION_SLOT_COUNT = 6


@dataclass(frozen=True)
class ActionSlotRange:
    """The source action indices represented by one model slot."""

    slot_index: int
    action_start: int
    action_end: int

    @property
    def action_indices(self) -> tuple[int, ...]:
        return tuple(range(self.action_start, self.action_end))


def _validate_action_count(action_count: int) -> None:
    if not isinstance(action_count, int) or action_count <= 0:
        raise ValueError("action_count must be a positive integer")


def action_slot_ranges(
    action_count: int,
    slot_count: int = MODEL_ACTION_SLOT_COUNT,
) -> tuple[ActionSlotRange, ...]:
    """Return the ordered source-action range represented by each slot.

    The proportional boundaries preserve order.  When there are fewer source
    actions than slots, a source action can intentionally occupy adjacent
    slots; when there are more source actions, a slot can intentionally merge
    adjacent source actions.
    """

    _validate_action_count(action_count)
    if not isinstance(slot_count, int) or slot_count <= 0:
        raise ValueError("slot_count must be a positive integer")

    ranges: list[ActionSlotRange] = []
    for slot_index in range(slot_count):
        start = min(action_count - 1, (slot_index * action_count) // slot_count)
        end = min(
            action_count,
            max(start + 1, ((slot_index + 1) * action_count) // slot_count),
        )
        ranges.append(ActionSlotRange(slot_index, start, end))
    return tuple(ranges)


def action_index_to_slot(
    action_index: int,
    action_count: int,
    slot_count: int = MODEL_ACTION_SLOT_COUNT,
) -> int:
    """Map one source action index to the first matching model slot."""

    _validate_action_count(action_count)
    if not isinstance(action_index, int) or not 0 <= action_index < action_count:
        raise ValueError("action_index is outside the action list")
    for item in action_slot_ranges(action_count, slot_count):
        if item.action_start <= action_index < item.action_end:
            return item.slot_index
    raise RuntimeError("Action slot mapping did not cover the source action")


def slot_label(slot_index: int, action_labels: list[str]) -> str:
    """Return the human-readable label shown for one model slot."""

    if not 0 <= slot_index < MODEL_ACTION_SLOT_COUNT:
        raise ValueError("slot_index is outside the model slot range")
    if not action_labels:
        raise ValueError("action_labels cannot be empty")
    ranges = action_slot_ranges(len(action_labels))
    item = ranges[slot_index]
    return "、".join(action_labels[item.action_start : item.action_end])


def slot_mapping(action_labels: list[str]) -> list[dict[str, object]]:
    """Serialize the mapping for dataset manifests and audit reports."""

    if not action_labels:
        raise ValueError("action_labels cannot be empty")
    ranges = action_slot_ranges(len(action_labels))
    return [
        {
            "slotIndex": item.slot_index,
            "slotLabel": "、".join(
                action_labels[item.action_start : item.action_end]
            ),
            "sourceActionIndices": list(item.action_indices),
            "sourceActionLabels": action_labels[
                item.action_start : item.action_end
            ],
        }
        for item in ranges
    ]

