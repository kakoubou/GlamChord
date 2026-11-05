"""ScoreModel to MusicXML. Totals are checked before writing; a bad bar raises rather than writing a bad file."""
from __future__ import annotations

from xml.sax.saxutils import escape

from glamchord.constants import CHORD_QUALITIES, THREE, TWO
from glamchord.pitch import fifths_to_spelling, spell_note, spelling_to_fifths, written_octave

XML_HEADER = ('<?xml version="1.0" encoding="UTF-8"?>\n'
              '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
              '"http://www.musicxml.org/dtds/partwise.dtd">\n')


def _pitch_xml(note: dict) -> str:
    alter = f"<alter>{note['alter']}</alter>" if note["alter"] else ""
    return f"<pitch><step>{note['step']}</step>{alter}<octave>{note['octave']}</octave></pitch>"


def _bracket(event: dict) -> str:
    parts = ""
    if ("tuplet_start" in event and event["tuplet_start"]):
        parts += '<tuplet type="start" bracket="yes"/>'
    if ("tuplet_stop" in event and event["tuplet_stop"]):
        parts += '<tuplet type="stop"/>'
    return parts


def _time_mod(event: dict) -> str:
    if not event["tuplet"]:
        return ""
    return f"<time-modification><actual-notes>{THREE}</actual-notes><normal-notes>{TWO}</normal-notes></time-modification>"


def _note_xml(note: dict, event: dict, *, voice: int, staff: int, chord_member: bool, is_tab: bool, colors: dict | None,
              bracket: bool) -> str:
    color = ""
    if colors is not None and note["confidence"] in colors and colors[note["confidence"]]:
        color = f' color="{colors[note["confidence"]]}"'
    ties, tied = "", ""
    if note["tie_stop"]:
        ties += '<tie type="stop"/>'
        tied += '<tied type="stop"/>'
    if note["tie_start"]:
        ties += '<tie type="start"/>'
        tied += '<tied type="start"/>'
    tech = ""
    if is_tab:
        tech = f"<technical><string>{note['string']}</string><fret>{note['fret']}</fret></technical>"
    tuplet = _bracket(event) if bracket else ""
    notations = f"<notations>{tied}{tuplet}{tech}</notations>" if tied or tech or tuplet else ""
    dots = "<dot/>" * event["dots"]
    stem = "<stem>none</stem>" if is_tab else ""
    drum = note["drum"] if "drum" in note else None
    if drum is not None:
        head = f"<unpitched><display-step>{drum['display_step']}</display-step><display-octave>{drum['display_octave']}</display-octave></unpitched>"
        instrument = f'<instrument id="{drum["instrument_id"]}"/>'
        notehead = f"<notehead>{drum['notehead']}</notehead>"
        return (f"<note{color}>{'<chord/>' if chord_member else ''}{head}<duration>{event['duration']}</duration>{ties}"
                f"{instrument}<voice>{voice}</voice><type>{event['type']}</type>{dots}{_time_mod(event)}{notehead}"
                f"<staff>{staff}</staff>{notations}</note>")
    return (f"<note{color}>{'<chord/>' if chord_member else ''}{_pitch_xml(note)}<duration>{event['duration']}</duration>{ties}"
            f"<voice>{voice}</voice><type>{event['type']}</type>{dots}{_time_mod(event)}{stem}"
            f"<staff>{staff}</staff>{notations}</note>")


def _rest_xml(event: dict, *, voice: int, staff: int) -> str:
    hidden = ' print-object="no"' if event["hidden"] else ""
    if event["whole_bar"]:
        return f'<note{hidden}><rest measure="yes"/><duration>{event["duration"]}</duration><voice>{voice}</voice><staff>{staff}</staff></note>'
    dots = "<dot/>" * event["dots"]
    tuplet = _bracket(event)
    notations = f"<notations>{tuplet}</notations>" if tuplet else ""
    return (f'<note{hidden}><rest/><duration>{event["duration"]}</duration><voice>{voice}</voice><type>{event["type"]}</type>{dots}'
            f'{_time_mod(event)}<staff>{staff}</staff>{notations}</note>')


def _harmony_xml(chord: dict) -> str:
    root = fifths_to_spelling(spelling_to_fifths(chord["root"]))
    alter = f"<root-alter>{root.alter}</root-alter>" if root.alter else ""
    bass = ""
    if chord["bass"]:
        spelled = fifths_to_spelling(spelling_to_fifths(chord["bass"]))
        bass_alter = f"<bass-alter>{spelled.alter}</bass-alter>" if spelled.alter else ""
        bass = f"<bass><bass-step>{spelled.step}</bass-step>{bass_alter}</bass>"
    kind = CHORD_QUALITIES[chord["quality"]]["kind"]
    return f"<harmony><root><root-step>{root.step}</root-step>{alter}</root><kind>{kind}</kind>{bass}<staff>1</staff></harmony>"


def _clef_xml(staff: dict, clefs: dict) -> str:
    clef = clefs[staff["kind"]]
    octave = f"<clef-octave-change>{clef['octave_change']}</clef-octave-change>" if clef["octave_change"] else ""
    return f'<clef number="{staff["number"]}"><sign>{clef["sign"]}</sign><line>{clef["line"]}</line>{octave}</clef>'


def _staff_details(staff: dict) -> str:
    if staff["kind"] != "tab":
        return ""
    rows = ""
    for line, midi in enumerate(staff["tuning"], start=1):
        spelling = spell_note(midi, 0, None)
        alter = f"<tuning-alter>{spelling.alter}</tuning-alter>" if spelling.alter else ""
        rows += (f'<staff-tuning line="{line}"><tuning-step>{spelling.step}</tuning-step>{alter}'
                 f"<tuning-octave>{written_octave(midi, spelling)}</tuning-octave></staff-tuning>")
    return f'<staff-details number="{staff["number"]}"><staff-lines>{len(staff["tuning"])}</staff-lines>{rows}</staff-details>'


def _metronome(bpm: float, time: dict, compound: dict) -> str:
    """x/8 compound meters show a dotted quarter; <sound tempo> is always in quarter notes."""
    if time["beat_type"] == compound["beat_type"] and time["beats"] % THREE == 0:
        shown = round(bpm * TWO / THREE, compound["round_digits"])
        unit = "<beat-unit>quarter</beat-unit><beat-unit-dot/>"
    else:
        shown, unit = bpm, "<beat-unit>quarter</beat-unit>"
    return (f'<direction placement="above"><direction-type><metronome>{unit}<per-minute>{shown}</per-minute></metronome>'
            f'</direction-type><staff>1</staff><sound tempo="{bpm}"/></direction>')


def _attributes(measure: dict, previous: dict | None, part: dict, staves: list[dict], divisions: int, clefs: dict) -> str:
    parts = ""
    if previous is None:
        parts += f"<divisions>{divisions}</divisions>"
    if previous is None or previous["key_fifths"] != measure["key_fifths"]:
        parts += f"<key><fifths>{measure['key_fifths']}</fifths></key>"
    if previous is None or previous["time"] != measure["time"]:
        parts += f"<time><beats>{measure['time']['beats']}</beats><beat-type>{measure['time']['beat_type']}</beat-type></time>"
    if previous is None:
        if len(staves) > 1:
            parts += f"<staves>{len(staves)}</staves>"
        parts += "".join(_clef_xml(staff, clefs) for staff in staves)
        parts += "".join(_staff_details(staff) for staff in staves)
    return f"<attributes>{parts}</attributes>" if parts else ""


def _measure_xml(measure: dict, previous: dict | None, part: dict, staves: list[dict], keep: set[int], options: dict) -> str:
    attrs = _attributes(measure, previous, part, staves, options["divisions"], options["clefs"])
    colors = options["colors"]
    implicit = ' implicit="yes"' if measure["implicit"] else ""
    body = attrs
    if options["show_tempo"] and measure["tempo_bpm"] is not None:
        body += _metronome(measure["tempo_bpm"], measure["time"], options["compound"])
    tab_staves = {s["number"] for s in staves if s["kind"] == "tab"}
    chords_by_tick = {c["tick"]: c for c in measure["chords"]} if options["show_chords"] else {}
    wrote = False
    for row in measure["voices"]:
        if row["staff"] not in keep:
            continue
        if wrote:
            body += f"<backup><duration>{measure['ticks']}</duration></backup>"
        wrote = True
        is_tab = row["staff"] in tab_staves
        primary_row = row["staff"] == 1 and row["voice"] == 1
        for event in row["events"]:
            if primary_row and event["tick"] in chords_by_tick:
                body += _harmony_xml(chords_by_tick[event["tick"]])
            if event["rest"]:
                body += _rest_xml(event, voice=row["voice"], staff=row["staff"])
                continue
            for index, note in enumerate(event["notes"]):
                body += _note_xml(note, event, voice=row["voice"], staff=row["staff"], chord_member=index > 0, is_tab=is_tab,
                                  colors=colors, bracket=index == 0)
    return f'<measure number="{measure["number"]}"{implicit}>{body}</measure>'


def check_part(part: dict) -> None:
    """Raise when any voice in any bar does not add up to the bar length."""
    for measure in part["measures"]:
        for row in measure["voices"]:
            total = sum(event["duration"] for event in row["events"])
            if total != measure["ticks"]:
                raise ValueError(f"{part['instrument']} bar {measure['number']} staff {row['staff']} voice {row['voice']}: "
                                 f"{total} ticks, expected {measure['ticks']}")


def _part_header(part: dict, part_id: str) -> str:
    midi = part["midi_program"]
    channel = part["midi_channel"]
    if part["instrument"] == "drums":
        instruments = "".join(f'<score-instrument id="{d["instrument_id"]}"><instrument-name>{escape(d["name"])}</instrument-name></score-instrument>'
                              for d in part["drum_kit"])
        midis = "".join(f'<midi-instrument id="{d["instrument_id"]}"><midi-channel>{channel}</midi-channel><midi-unpitched>{d["midi_unpitched"]}</midi-unpitched></midi-instrument>'
                        for d in part["drum_kit"])
        return f'<score-part id="{part_id}"><part-name>{escape(part["part_name"])}</part-name>{instruments}{midis}</score-part>'
    return (f'<score-part id="{part_id}"><part-name>{escape(part["part_name"])}</part-name>'
            f'<score-instrument id="{part_id}-I1"><instrument-name>{escape(part["part_name"])}</instrument-name></score-instrument>'
            f'<midi-instrument id="{part_id}-I1"><midi-channel>{channel}</midi-channel><midi-program>{midi}</midi-program></midi-instrument></score-part>')


def write_score(parts: list[dict], title: str, options: dict) -> str:
    """Render one document. `parts` are ScoreModels in top-to-bottom order, each with its own options."""
    header = "".join(_part_header(part, f"P{i}") for i, part in enumerate(parts, start=1))
    bodies = ""
    for i, part in enumerate(parts, start=1):
        check_part(part)
        keep = {s["number"] for s in part["staves"]}
        staves = list(part["staves"])
        if part["drop_tab"]:
            keep -= {s["number"] for s in staves if s["kind"] == "tab"}
            staves = [s for s in staves if s["kind"] != "tab"]
        opts = {**options, "show_chords": part["show_chords"], "show_tempo": part["show_tempo"]}
        measures = ""
        previous = None
        for measure in part["measures"]:
            measures += _measure_xml(measure, previous, part, staves, keep, opts)
            previous = measure
        bodies += f'<part id="P{i}">{measures}</part>'
    return (f'{XML_HEADER}<score-partwise version="4.0"><work><work-title>{escape(title)}</work-title></work>'
            f"<part-list>{header}</part-list>{bodies}</score-partwise>\n")


