"""Split one stem's two players by stereo position (spec 10.7).

Steps: a soft time-frequency pan mask writes a left and a right sub-stem; each is transcribed; per bar,
the share of notes both sides agree on says whether two players play different things there. Those
bars take each side's notes; the other bars take the whole stem's transcription and give it to the
louder side. A song is split only when enough bars have two players, so a centred or doubled part
stays one part.
"""
from __future__ import annotations

import librosa
import numpy as np
import soundfile as sf

from glamchord.constants import DECIBELS_PER_POWER_DECADE, MIDI_PITCHES, TWO
from glamchord.jsonio import read_json, write_json
from glamchord.song import Song

TWO_PLAYERS = "two"
ONE_PLAYER = "one"


def pan_masks(left: np.ndarray, right: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Soft masks on the STFT: 1 where only the left channel sounds, 0.5 in the centre."""
    magnitude_l, magnitude_r = np.abs(left), np.abs(right)
    total = magnitude_l + magnitude_r
    pan = np.divide(magnitude_r - magnitude_l, total, out=np.zeros_like(total), where=total > 0)
    mask_left = np.clip(1 / TWO - params["pan_slope"] * pan, 0, 1)
    return mask_left, 1 - mask_left


def split_audio(y: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return left and right stereo sub-stems and their per-frame energy (for side dominance)."""
    hop = params["hop_length"]
    stft = [librosa.stft(y[:, ch], n_fft=params["n_fft"], hop_length=hop) for ch in range(TWO)]
    mask_left, mask_right = pan_masks(stft[0], stft[1], params)
    energy = np.abs(stft[0]) ** TWO + np.abs(stft[1]) ** TWO
    sides = []
    for mask in (mask_left, mask_right):
        sides.append(np.stack([librosa.istft(s * mask, hop_length=hop, length=len(y)) for s in stft], axis=1))
    return sides[0], sides[1], (mask_left * energy).sum(axis=0), (mask_right * energy).sum(axis=0)


def shared_flags(notes: list[dict], others: list[dict], tolerance: float) -> np.ndarray:
    """For each note: does the other side have the same pitch within `tolerance` seconds of its onset?"""
    onsets: dict[int, np.ndarray] = {}
    for note in others:
        onsets.setdefault(note["pitch"], []).append(note["start_t"])
    onsets = {pitch: np.array(times) for pitch, times in onsets.items()}
    return np.array([note["pitch"] in onsets and bool(np.min(np.abs(onsets[note["pitch"]] - note["start_t"])) <= tolerance)
                     for note in notes], dtype=bool)


def bar_index(times: np.ndarray, bars: list[dict]) -> np.ndarray:
    starts = np.array([bar["start_t"] for bar in bars])
    return np.clip(np.searchsorted(starts, times, side="right") - 1, 0, len(bars) - 1)


def bar_labels(left: list[dict], right: list[dict], bars: list[dict], params: dict) -> list[str | None]:
    """Label each bar two players / one player; bars with too few notes copy the nearest labelled bar."""
    tolerance = params["match_tolerance"]
    n = len(bars)
    notes = np.zeros(n)
    shared = np.zeros(n)
    for side, other in ((left, right), (right, left)):
        if not side:
            continue
        index = bar_index(np.array([note["start_t"] for note in side]), bars)
        flags = shared_flags(side, other, tolerance)
        np.add.at(notes, index, 1)
        np.add.at(shared, index, flags.astype(float))
    raw: list[str | None] = []
    for count, agree in zip(notes, shared):
        if count < params["min_bar_notes"]:
            raw.append(None)
        else:
            raw.append(TWO_PLAYERS if agree / count <= params["shared_max"] else ONE_PLAYER)
    labelled = [i for i, label in enumerate(raw) if label is not None]
    if not labelled:
        return [None] * n
    filled = [raw[min(labelled, key=lambda j: abs(j - i))] for i in range(n)]
    half = params["smooth_bars"] // TWO
    smoothed = []
    for i in range(n):
        window = filled[max(0, i - half):i + half + 1]
        smoothed.append(max(set(window), key=window.count) if raw[i] is not None or notes[i] else None)
    return smoothed


def compose(whole: list[dict], left: list[dict], right: list[dict], bars: list[dict], labels: list[str | None],
            side_energy: tuple[np.ndarray, np.ndarray], frame_rate: float, params: dict) -> tuple[list[dict], list[dict], list[int]]:
    """Notes of the left and right parts, and the owner (0 left, 1 right) of each single-player bar."""
    owners = []
    for bar in bars:
        a, b = int(bar["start_t"] * frame_rate), max(int(bar["end_t"] * frame_rate), int(bar["start_t"] * frame_rate) + 1)
        energy_l, energy_r = float(side_energy[0][a:b].sum()), float(side_energy[1][a:b].sum())
        ratio_db = DECIBELS_PER_POWER_DECADE * np.log10((energy_r + np.finfo(float).tiny) / (energy_l + np.finfo(float).tiny))
        owners.append(1 if ratio_db >= params["side_dominance_db"] else 0)

    def pick(notes: list[dict], keep) -> list[dict]:
        if not notes:
            return []
        index = bar_index(np.array([note["start_t"] for note in notes]), bars)
        return [note for note, i in zip(notes, index) if keep(int(i))]

    two = lambda i: labels[i] == TWO_PLAYERS
    first = pick(left, two) + pick(whole, lambda i: not two(i) and owners[i] == 0)
    second = pick(right, two) + pick(whole, lambda i: not two(i) and owners[i] == 1)
    order = lambda note: (note["start_t"], note["pitch"])
    return sorted(first, key=order), sorted(second, key=order), owners


def pitch_profile(pitches: list[int], params: dict) -> np.ndarray:
    """Smoothed share of notes per MIDI pitch: where in the register this player usually plays."""
    histogram = np.bincount(np.array(pitches, dtype=int), minlength=MIDI_PITCHES).astype(float)[:MIDI_PITCHES]
    offsets = np.arange(-params["profile_radius"], params["profile_radius"] + 1)
    kernel = np.exp(-(offsets / params["profile_sigma"]) ** TWO / TWO)
    smoothed = np.convolve(histogram, kernel, mode="same")
    return smoothed / max(smoothed.sum(), np.finfo(float).tiny) + params["profile_floor"]


def remove_bleed(left: list[dict], right: list[dict], bars: list[dict], labels: list[str | None], params: dict
                 ) -> tuple[list[list[dict]], list[list[dict]]]:
    """Drop notes a side picked up from the other player, in two-player bars only.

    The players are told apart the way a listener does without stereo: by register. Each side's
    profile comes from its notes the other side does not share. A note the other side also plays
    goes to the side whose register it fits (`paired_ratio`); with `unpaired`, a note far inside the
    other side's register goes too, even when the other side's transcription missed it.
    feeling_good bars 10-14: guitar 2 plays MIDI 68-73 but had ten notes at 41-46 that were guitar 1's.
    """
    if not params["enabled"]:
        return [left, right], [[], []]
    tolerance = params["match_tolerance"]
    two = {i for i, label in enumerate(labels) if label == TWO_PLAYERS}

    def in_two(notes: list[dict]) -> np.ndarray:
        if not notes:
            return np.zeros(0, dtype=bool)
        return np.isin(bar_index(np.array([note["start_t"] for note in notes]), bars), list(two))

    sides = [left, right]
    active = [in_two(side) for side in sides]
    paired = [shared_flags(sides[k], sides[1 - k], tolerance) for k in range(TWO)]
    profiles = [pitch_profile([note["pitch"] for note, a, p in zip(sides[k], active[k], paired[k]) if a and not p], params)
                for k in range(TWO)]
    kept: list[list[dict]] = [[], []]
    dropped: list[list[dict]] = [[], []]
    for k in range(TWO):
        own, other = profiles[k], profiles[1 - k]
        for note, a, p in zip(sides[k], active[k], paired[k]):
            ratio = other[note["pitch"]] / own[note["pitch"]]
            if a and p and ratio >= params["paired_ratio"]:
                dropped[k].append({**note, "reason": "bleed:paired"})
            elif a and not p and params["unpaired"] and ratio >= params["unpaired_ratio"]:
                dropped[k].append({**note, "reason": "bleed:register"})
            else:
                kept[k].append(note)
    return kept, dropped


def decide_split(left: list[dict], right: list[dict], bars: list[dict], labels: list[str | None], params: dict) -> tuple[bool, str]:
    labelled = [label for label in labels if label is not None]
    two_bars = {i for i, label in enumerate(labels) if label == TWO_PLAYERS}
    if not labelled:
        return False, "左右两边都几乎没有音"
    share = len(two_bars) / len(labelled)
    counts = []
    for side in (left, right):
        index = bar_index(np.array([note["start_t"] for note in side]), bars) if side else np.array([], dtype=int)
        counts.append(sum(int(i) in two_bars for i in index))
    side_share = min(counts) / max(sum(counts), 1)
    if share < params["min_split_share"]:
        return False, f"只有 {share:.0%} 的小节左右两边弹的不同，按一件乐器处理（可能只有一把，或两把弹的相同）"
    if side_share < params["min_side_share"]:
        return False, f"两边弹的不同的小节里，较少的一边只有 {side_share:.0%} 的音，按一件乐器处理"
    return True, f"{share:.0%} 的小节左右两边弹的不同，拆成两份谱"


def run_split(song: Song, source: str) -> bool:
    """Write the sub-stems, transcribe them, and the derived parts' raw notes. Returns whether it split."""
    from glamchord.parts.transcribe import part_dir, transcribe_to
    params = song.cfg["stereo_split"][source]
    stems_dir = song.dir / song.cfg["separate"]["stems_dir"]
    stem = stems_dir / f"{song.cfg['parts'][source]['stem']}.wav"
    out = part_dir(song, source) / "split"
    out.mkdir(parents=True, exist_ok=True)
    y, sr = sf.read(stem, always_2d=True)
    names = params["parts"]
    if y.shape[1] < TWO:
        write_json(out / "split.json", {"split": False, "reason": "音轨是单声道，无法按左右拆分", "parts": names})
        return False
    left_audio, right_audio, energy_l, energy_r = split_audio(y, params)
    sides = []
    for name, audio in zip(names, (left_audio, right_audio)):
        sf.write(stems_dir / f"{name}.wav", audio, sr)
        transcribe_to(song, name, out / name)
        sides.append(read_json(out / name / "raw_notes.json")["notes"])
    bars = read_json(song.dir / "context.json")["bars"]
    labels = bar_labels(sides[0], sides[1], bars, params)
    split, reason = decide_split(sides[0], sides[1], bars, labels, params)
    whole = read_json(part_dir(song, source) / "raw_notes.json")
    sides, bleed = remove_bleed(sides[0], sides[1], bars, labels, params["bleed"])
    for name, notes in zip(names, bleed):
        write_json(out / name / "bleed_notes.json", {"notes": notes})
    first, second, owners = compose(whole["notes"], sides[0], sides[1], bars, labels, (energy_l, energy_r),
                                    sr / params["hop_length"], params)
    if split:
        for name, notes in zip(names, (first, second)):
            target = part_dir(song, name)
            target.mkdir(parents=True, exist_ok=True)
            write_json(target / "raw_notes.json", {**whole, "instrument": name, "notes": notes, "split_from": source})
    numbers = [bar["number"] for bar in bars]
    write_json(out / "split.json", {
        "split": split, "reason": reason, "parts": names,
        "two_player_bars": [numbers[i] for i, label in enumerate(labels) if label == TWO_PLAYERS],
        "one_player_bars": [[numbers[i], names[owners[i]]] for i, label in enumerate(labels) if label == ONE_PLAYER],
        "notes": {names[0]: len(first), names[1]: len(second)},
        "bleed": {name: len(notes) for name, notes in zip(names, bleed)}})
    return split


def split_result(song: Song, source: str) -> dict | None:
    from glamchord.parts.transcribe import part_dir
    path = part_dir(song, source) / "split" / "split.json"
    return read_json(path) if path.exists() else None


def expand(song: Song, instruments: list[str]) -> list[str]:
    """Replace a split source by its derived parts, in place, so score order stays stable."""
    result = []
    for name in instruments:
        enabled = name in song.cfg["stereo_split"] and song.cfg["stereo_split"][name]["enabled"]
        found = split_result(song, name) if enabled else None
        result.extend(found["parts"] if found and found["split"] else [name])
    return result
