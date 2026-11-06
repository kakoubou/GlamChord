"""S12: report.md, the human checklist for what to review (spec 15.2)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from glamchord.jsonio import read_json
from glamchord.pitch import chord_pitch_classes
from glamchord.constants import HUNDRED, SEMITONES_PER_OCTAVE


def bar_flags(quantized: list[dict], chords: list[dict], bars: list[dict], params: dict) -> tuple[list, list]:
    """Bars with the highest low-confidence share and the highest share of notes outside the chord."""
    totals: dict[int, int] = defaultdict(int)
    low: dict[int, int] = defaultdict(int)
    outside: dict[int, int] = defaultdict(int)
    ordered = sorted(chords, key=lambda c: (c["bar"], c["tick"]))
    for note in quantized:
        totals[note["bar"]] += 1
        if note["confidence"] != "high":
            low[note["bar"]] += 1
        current = None
        for chord in ordered:
            if (chord["bar"], chord["tick"]) > (note["bar"], note["start_tick"]):
                break
            current = chord
        if current and note["pitch"] % SEMITONES_PER_OCTAVE not in chord_pitch_classes(current["root"], current["quality"]):
            outside[note["bar"]] += 1
    def worst(counter: dict[int, int]) -> list[tuple[int, float]]:
        rows = [(bar, counter[bar] / totals[bar]) for bar in totals if counter[bar] and totals[bar] >= params["min_notes_in_bar"]]
        return sorted(rows, key=lambda row: -row[1])[:params["top_bars"]]
    return worst(low), worst(outside)


def _accidentals(name: str) -> str:
    """Note names in the report use the music signs: Ab is A♭, F# is F♯."""
    return name[:1] + name[1:].replace("b", "♭").replace("#", "♯")


def _ranges(numbers: list[int]) -> str:
    """Bar numbers as compact ranges: 第 3～7、10 小节."""
    if not numbers:
        return "无"
    spans, start, prev = [], numbers[0], numbers[0]
    for n in [*numbers[1:], None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        spans.append(f"{start}～{prev}" if prev > start else f"{start}")
        if n is not None:
            start = prev = n
    return "第 " + "、".join(spans) + " 小节"


def _bars(rows: list[tuple[int, float]]) -> str:
    return "、".join(f"第 {b} 小节（{s * HUNDRED:.0f}%）" for b, s in rows)


def write_report(song_dir: Path, *, song_name: str, instruments: list[str], failed: dict[str, str], cfg: dict) -> str:
    """The report is written in Chinese; labels for program names come from cfg["report"]["labels"]."""
    context = read_json(song_dir / "context.json")
    selection = read_json(song_dir / "selection.json")
    chords_doc = read_json(song_dir / cfg["chords"]["file"])
    params = cfg["report"]
    labels = params["labels"]
    stem_label = lambda name: labels["stems"][name] if name in labels["stems"] else name
    source_label = lambda name: labels["sources"][name] if name in labels["sources"] else name
    key = context["initial_key"]
    mode = labels["modes"][key["mode"]] if key["mode"] in labels["modes"] else key["mode"]
    lines = [f"# {song_name}：转谱报告", "", "**这是草稿，需要人工校对。** "
             "六线谱指法基于所设的调弦。Claude 听不到音频，这里的判断都来自数值。", ""]
    lines += ["## 全曲", "",
              f"- 速度：{context['tempo_stability']['median_bpm']} BPM（各小节的标准差 {context['tempo_stability']['bar_bpm_std']}）",
              f"- 初始调：{_accidentals(key['tonic'])} {mode}（调号 {key['fifths']}，置信度 {key['confidence']}）",
              f"- 音准偏差：{context['tuning_offset_cents']} 音分", f"- 小节数：{len(context['bars'])}",
              f"- 和弦已用贝斯校正：{'是' if chords_doc['refined'] else '否'}"]
    lines.append("- 变拍：" + ("无" if not context["meter_changes"] else ""))
    for change in context["meter_changes"]:
        lines.append(f"  - 第 {change['bar']} 小节（{change['start_t']:.2f} 秒）：{change['time']['beats']}/{change['time']['beat_type']}，"
                     f"置信度 {change['confidence']}，{source_label(change['source'])}，依据：{'；'.join(change['reasons']) or '只靠小节线拟合'}")
    lines.append("- 转调：" + ("无" if not context["key_changes"] else ""))
    for change in context["key_changes"]:
        lines.append(f"  - 第 {change['bar']} 小节（{change['start_t']:.2f} 秒）：{change['name']}（调号 {change['fifths']}），"
                     f"置信度 {change['confidence']}，{source_label(change['source'])}，依据：{'；'.join(change['reasons'])}")
    if context["warnings"]:
        lines += ["", "### 警告", ""] + [f"- {w}" for w in context["warnings"]]
    if "notes" in chords_doc and chords_doc["notes"]:
        lines += ["", "### 和弦校正说明", ""] + [f"- {n}" for n in chords_doc["notes"]]

    lines += ["", "## 分轨", ""]
    for stem, row in selection["stems"].items():
        lines.append(f"- **{stem_label(stem)}**（{stem}）：{'出谱' if row['valid'] else '跳过'}。{row['reason']}")
    splits = {}
    for source, spec in cfg["stereo_split"].items():
        path = song_dir / "parts" / source / "split" / "split.json"
        if spec["enabled"] and source in selection["instruments"] and path.exists():
            splits[source] = read_json(path)
            lines.append(f"- **{stem_label(source)}按左右声道拆分**：{splits[source]['reason']}。")
    if failed:
        lines += ["", "## 失败的音轨", ""] + [f"- **{stem_label(inst)}** 失败，总谱中缺少这件乐器：{why}" for inst, why in failed.items()]

    for inst in instruments:
        part_path = song_dir / "parts" / inst
        part = read_json(part_path / "report.json")
        quantized = read_json(part_path / "quantized.json")["notes"]
        stats = part["stats"]
        name = read_json(part_path / "score_part.json")["part_name"]
        lines += ["", f"## {stem_label(inst)}（谱上乐器：{name}）", ""]
        reasons = params["drop_reasons"]
        removed = "、".join(f"{reasons[k]} {stats[k]}" for k in reasons if k in stats and stats[k])
        lines.append(f"- 原始音 {stats['raw']} 个；删除：{removed or '无'}；保留 {stats['kept']} 个；推断补出 {stats['inferred']} 个")
        is_percussion = inst in params["percussion_parts"]
        if is_percussion:
            lines.append("- 置信度：无。鼓的转录工具给每一击相同的力度，所以全部画成黑色；这里的黑色不代表已经核对过。"
                         "请重点听鼓的种类有没有分错，尤其是通鼓和踩镲。")
        else:
            confidence = labels["confidence"]
            lines.append("- 置信度：" + "、".join(f"{confidence[k] if k in confidence else k} {v}" for k, v in sorted(part["confidence"].items())))
        for source, result in splits.items():
            if result["split"] and inst in result["parts"]:
                side = "左" if inst == result["parts"][0] else "右"
                single = [bar for bar, owner in result["one_player_bars"] if owner == inst]
                lines.append(f"- 从{stem_label(source)}音轨按左右声道拆出，这是偏{side}的一把。两把弹的不同的小节用{side}侧的转录："
                             f"{_ranges(result['two_player_bars'])}。只有一把（或两把相同）、且这一侧较响的小节，"
                             f"用整条音轨的转录：{_ranges(single)}")
                if "bleed" in result and result["bleed"][inst]:
                    lines.append(f"- 判为另一把吉他串进来、已删掉的音：{result['bleed'][inst]} 个（按音区判断，"
                                 f"见 `parts/{source}/split/{inst}/bleed_notes.json`）")
        lines.append(f"- 已去除的整体时间偏移：{part['offset_seconds'] * params['milliseconds_per_second']:.0f} 毫秒；重复组：{part['repeat_groups']} 个")
        if part["unplayable"]:
            lines.append("- 无法演奏的音（通常是转录错误）：" + "、".join(
                f"第 {u['bar']} 小节 tick {u['tick']} 音高 {u['pitch']}" for u in part["unplayable"][:params["top_list"]]))
        if part["template_missing"]:
            lines.append(f"- 重复模板里有、但缺乏证据所以没补的音：{len(part['template_missing'])} 个")
        if part["below_range"] or part["above_range"]:
            lines.append(f"- 超出记谱音域：低于 {part['below_range']} 个，高于 {part['above_range']} 个")
        if inst == params["melody_part"]:
            shift = part["octave_shift"]
            outcome = ("已触发，整体升高一个八度，所以合成音比歌手高一个八度" if shift
                       else "未触发，音高与演唱一致")
            lines.append(f"- 这一行是用小提琴记谱的人声旋律。八度规则：{outcome}。")
        low, outside = bar_flags(quantized, chords_doc["chords"], context["bars"], params)
        if low and not is_percussion:
            lines.append("- **优先校对**（非高置信度音的比例）：" + _bars(low))
        if outside and not is_percussion:
            lines.append("- 不在和弦内的音的比例（只报告，不改音符）：" + _bars(outside))
        lines.append(f"- 合成音：`parts/{inst}/part.wav`")
        lines.append(f"- 录音分离出的原音轨：`parts/{inst}/{cfg['notation']['stem_copy_file']}`")
    lines += ["", "## 总谱", "", "- 乐谱：`score/full.mscz`", "- 合成音：`score/full.wav`",
              "- 总谱每次都从程序的谱面数据重新生成。v1 不读取你在 `edited/` 里做的修改。", ""]
    return "\n".join(lines)
