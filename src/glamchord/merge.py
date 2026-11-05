"""S11: build the full score from ScoreModels. Reads no audio (spec 11)."""
from __future__ import annotations

from glamchord.musicxml import write_score


def check_alignment(parts: list[dict]) -> None:
    """Every part must agree on every bar. A mismatch means mixed file versions, so it is an error."""
    reference = parts[0]
    for part in parts[1:]:
        if len(part["measures"]) != len(reference["measures"]):
            raise ValueError(f"{part['instrument']} has {len(part['measures'])} bars, "
                             f"{reference['instrument']} has {len(reference['measures'])}")
        for a, b in zip(reference["measures"], part["measures"]):
            for field in ("number", "time", "key_fifths", "ticks", "tempo_bpm", "implicit"):
                if a[field] != b[field]:
                    raise ValueError(f"bar {a['number']}: {field} differs between {reference['instrument']} and {part['instrument']}")


def order_parts(parts: list[dict], orders: dict[str, int]) -> list[dict]:
    return sorted(parts, key=lambda part: orders[part["instrument"]])


def full_score(parts: list[dict], *, title: str, orders: dict[str, int], keep_tab: bool, options: dict,
               percussion: set[str]) -> str:
    """One <part> per instrument. Chord and tempo marks appear only on the top pitched instrument."""
    ordered = order_parts(parts, orders)
    check_alignment(ordered)
    pitched = [part for part in ordered if part["instrument"] not in percussion]
    top = pitched[0] if pitched else ordered[0]
    rows = []
    for part in ordered:
        is_top = part["instrument"] == top["instrument"]
        rows.append({**part, "show_chords": is_top and part["instrument"] not in percussion,
                     "show_tempo": is_top, "drop_tab": not keep_tab})
    return write_score(rows, title, options)
