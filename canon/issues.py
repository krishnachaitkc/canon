"""Turn a run result into review cards: one card per issue, one place per fix.

`app.py` draws these; this module owns the lanes, the sentences, the status and the
change list. Every finding lands in exactly one card.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from .joins import PLACE_HINT, PLACE_WHY

KIND_LABELS = {
    "name": "NAME",
    "voice": "VOICE",
    "time": "TIME OF DAY",
    "place": "PLACE",
    "typo": "SPOKEN TYPO",
    "format": "FORMAT",
}
KIND_TITLES = {
    "name": "Name",
    "voice": "Voice label",
    "time": "Time of day",
    "place": "Place",
    "typo": "Spoken typo",
    "format": "Format",
}
WHERE_ORDER = {"heard": 0, "voice": 1, "seen": 2, "notes": 3}
WHERE_LABELS = {"heard": "Heard", "voice": "Voice", "seen": "Seen", "notes": "Notes"}
SEVERITY_WHERE = {
    "audible": "heard",
    "voice": "voice",
    "visible": "seen",
    "notes": "notes",
}
LANES = ("ready", "check", "hand")
LANE_TITLES = {
    "ready": "Ready to fix",
    "check": "Check first",
    "hand": "Fix by hand",
}
LANE_RULES = {
    "ready": "Canon is sure and can change these for you. One click: Fix all ready.",
    "check": "A fix is ready, but one wrong change here would end up in the final episode. Read each card, then press Fix.",
    "hand": "Only you know the story here, so Canon leaves these to you. Read each card, decide, then edit your script.",
}
HOW_FOUND = {
    "rule": "Rule",
    "check": "You decide",
    "code": "No-AI guess",
}
BANNED = ("canonical", "finding", "approve", "group", "detector", "severity", "patch", "report-only")
_REPLACE = {
    "canonical": "standard",
    "finding": "item",
    "approved": "accepted",
    "approve": "accept",
    "group": "set",
    "detector": "checker",
    "severity": "importance",
    "patch": "fix",
    "report-only": "notes only",
}
_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


@dataclass(frozen=True)
class Card:
    id: str
    kind: str
    lane: str
    title: str
    sentence: str
    where: str
    places: tuple[str, ...]
    fixable: tuple[str, ...]
    episodes: tuple[int, ...]
    how_found: str
    problem: str = ""
    why: str = ""
    options: tuple[str, ...] = ()
    default: str = ""
    reason: str = ""
    group_id: str = ""
    findings: tuple[Any, ...] = field(default=(), repr=False, compare=False)

    @property
    def kind_label(self) -> str:
        return KIND_LABELS[self.kind]

    @property
    def where_label(self) -> str:
        return WHERE_LABELS[self.where]

    @property
    def lane_title(self) -> str:
        return LANE_TITLES[self.lane]

    @property
    def lane_rule(self) -> str:
        return LANE_RULES[self.lane]


def word(number: int) -> str:
    return _WORDS[number] if 0 <= number < len(_WORDS) else str(number)


def safe_text(text: str) -> str:
    """Plain on-screen text: no banned word survives into a card."""
    value = str(text or "")
    for bad, plain in _REPLACE.items():
        value = value.replace(bad, plain).replace(bad.title(), plain.capitalize())
    return value


def is_fixable(finding) -> bool:
    edit = getattr(finding, "edit", None)
    return bool(edit and edit.new and edit.new != edit.old)


def _severity_of(finding) -> str:
    return SEVERITY_WHERE.get(getattr(finding, "severity", ""), "notes")


def _where(findings: Iterable) -> str:
    return min((_severity_of(f) for f in findings), key=lambda w: WHERE_ORDER[w])


def _badge(findings: Iterable) -> str:
    findings = list(findings)
    source = findings[0].source if findings else "check"
    confidence = findings[0].confidence if findings else ""
    if source == "ai":
        return f"AI · {confidence}" if confidence else "AI"
    return HOW_FOUND.get(source, "You decide")


def _label_at(edit_at: str) -> str:
    part = edit_at[:-5] if edit_at.endswith(".time") else edit_at
    return part.replace(".S", " S").replace(".", " ")


def _episode_text(ep: int) -> str:
    return f"E{ep:02d}"


def _join_and(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _quote(items: Iterable[str]) -> str:
    return ", ".join(f"'{item}'" for item in items)


def _article(value: str) -> str:
    return "an" if value[:1].lower() in "aeiou" else "a"


def _time_short(start: str) -> str:
    return (start or "")[:5]


def _scene_short(label: str) -> str:
    """'E02 S01' -> 'E02 S1', the way a person says it."""
    return re.sub(r"\bS0*(\d+)\b", r"S\1", label or "")


def _quoted_list(items: Iterable[str]) -> str:
    return _join_and([f"'{item}'" for item in items])


def _counted(spellings: Iterable[str], counts: dict[str, int], unit: str = "") -> str:
    parts = []
    for spelling in spellings:
        if counts:
            suffix = f" {unit}" if unit else ""
            parts.append(f"{spelling} ({counts.get(spelling, 0)}{suffix})")
        else:
            parts.append(spelling)
    return ", ".join(parts)


def _choice_why(chosen: str, counts: dict[str, int], unit: str, source: str, what: str) -> str:
    """Why this spelling or label is suggested, without overstating the evidence.

    What was checked comes first (the AI, or only Canon's code), then the choice: a clear
    favourite, a close call the person should settle, or an AI pick that is not the most used.
    """
    if source == "ai":
        checked = f"The AI checked that these are one {what}."
    else:
        checked = f"Canon's code thinks these are one {what}; no AI checked it."
    if not counts:
        return f"{checked} Canon suggests '{chosen}'. You can pick another in Details."
    total = sum(counts.values())
    picked = counts.get(chosen, 0)
    rivals = sorted(((n, s) for s, n in counts.items() if s != chosen), reverse=True)
    if rivals and picked < rivals[0][0]:
        return (
            f"{checked} The AI picked '{chosen}' ({picked} of {total} {unit}), not the most used "
            "one. You can pick another in Details."
        )
    if rivals and 5 * rivals[0][0] >= 4 * picked:  # the runner-up has 80% or more: a close call
        runner_n, runner = rivals[0]
        return (
            f"{checked} '{chosen}' ({picked}) and '{runner}' ({runner_n}) are used almost "
            "equally, so pick the right one in Details."
        )
    return (
        f"{checked} '{chosen}' is used most ({picked} of {total} {unit}), so Canon suggests it. "
        "You can pick another in Details."
    )


def _main_episode(findings: list) -> int:
    for finding in findings:
        if getattr(finding, "ep", 0):
            return int(finding.ep)
    return 0


def _name_card(key: str, findings: list, groups: dict, candidates: dict) -> Card:
    spot = key.split(":", 1)[1]
    group = groups.get(spot)
    first = findings[0]
    fixable = tuple(f.id for f in findings if is_fixable(f))
    episodes = tuple(sorted({int(f.ep) for f in findings if f.ep}))
    problem, why = "", ""
    if group is not None:
        spellings = list(group.spellings)
        wrong = [s for s in spellings if s != group.canonical]
        canonical = group.canonical
        title = f"{', '.join(wrong)} → {canonical}" if wrong else canonical
        where = _where(findings)
        verb = {"heard": "viewers hear", "seen": "viewers see", "notes": "the scripts write"}.get(
            where, "viewers hear"
        )
        all_of = "both" if len(spellings) == 2 else f"all {word(len(spellings))}"
        look = "look" if len(wrong) > 1 else "looks"
        sentence = (
            f"{_quote(wrong)} {look} like '{canonical}'. "
            f"{word(len(findings)).capitalize()} place{'s' if len(findings) != 1 else ''}, "
            f"{word(len(spellings))} spellings: {verb} {all_of}."
        )
        options, default, reason = tuple(spellings), canonical, safe_text(group.reason)
        candidate = candidates.get(group.id.split(".", 1)[0])
        # Count only this card's spellings: one look-alike candidate can hold two families.
        counts = (
            {s: n for s, n in dict(candidate.spellings).items() if s in spellings}
            if candidate is not None
            else {}
        )
        hears = {"heard": "Viewers would hear", "seen": "Viewers would see"}.get(where, "The scripts show")
        every = "both" if len(spellings) == 2 else f"all {word(len(spellings))}"
        source = getattr(group, "source", "ai")
        if counts:
            problem = (
                f"One name is spelled {len(spellings)} ways: "
                f"{_counted(spellings, counts)}. {hears} {every}."
            )
            why = _choice_why(canonical, counts, "times", source, "name")
        else:
            problem = (
                f"One name is spelled {len(spellings)} ways: {', '.join(spellings)}. "
                f"{hears} {every}."
            )
            why = _choice_why(canonical, {}, "times", source, "name")
    else:
        spellings = [part.strip() for part in first.found.split(" / ") if part.strip()]
        title = f"{_join_and(spellings)}?"
        where = _where(findings)
        sentence = (
            f"The AI was not sure whether {_quote(spellings[:1])[0] if len(spellings) == 1 else _join_and(_quote(spellings))} "
            "are one name. You decide."
        )
        if len(spellings) < 2:
            sentence = f"The AI was not sure about '{first.found}'. You decide."
        options, default, reason = (), "", safe_text(first.context)
        named = _join_and(spellings) if len(spellings) > 1 else f"'{first.found}'"
        problem = f"The AI could not tell whether {named} are one name."
        why = "If they are, give them one name. If not, leave both."
    lane = _lane(findings, fixable)
    return Card(
        id=key,
        kind="name",
        lane=lane,
        title=title,
        sentence=sentence,
        where=where,
        places=tuple(f.id for f in findings),
        fixable=fixable,
        episodes=episodes,
        how_found=_badge(findings),
        problem=safe_text(problem),
        why=safe_text(why),
        options=options,
        default=default,
        reason=reason,
        group_id=getattr(group, "id", ""),
        findings=tuple(findings),
    )


def _voice_card(key: str, findings: list, groups: dict, stats: dict) -> Card:
    spot = key.split(":", 1)[1]
    group = groups.get(spot)
    first = findings[0]
    fixable = tuple(f.id for f in findings if is_fixable(f))
    episodes = tuple(sorted({int(f.ep) for f in findings if f.ep}))
    lane = _lane(findings, fixable)
    problem, why = "", ""
    if group is not None and group.intentional:
        labels = ", ".join(group.labels)
        title = f"{labels} → one voice"
        sentence = "One person under several labels. Use one voice for all of them; the labels can stay."
        options, default = tuple(group.labels), group.canonical
        reason = safe_text(group.reason)
        problem = (
            f"{_join_and(list(group.labels))} are the same person, so they should share one voice. "
            f"With {word(len(group.labels))} labels, they would sound like {word(len(group.labels))} people."
        )
        why = (
            "Give them one voice. The AI thinks the different label may be on purpose (for "
            "example, to keep who it is a mystery), so Canon does not rename it. If it is not "
            "on purpose, rename it yourself."
        )
    elif group is not None:
        wrong = [label for label in group.labels if label != group.canonical]
        title = f"{', '.join(wrong)} → {group.canonical}"
        count = len(findings)
        speakers = ", ".join(wrong)
        verb = "speaks" if len(wrong) == 1 else "speak"
        voices = word(len(group.labels))
        sentence = (
            f"{speakers} {verb} {count} {'line' if count == 1 else 'lines'} that belong to "
            f"{group.canonical}. {voices.capitalize()} labels mean {voices} voices for one person."
        )
        options, default = tuple(group.labels), group.canonical
        reason = safe_text(group.reason)
        labels = list(group.labels)
        counts = {label: stats[label].lines for label in labels if label in stats}
        if counts:
            parts = [
                f"{label} ({counts.get(label, 0)} {'line' if counts.get(label, 0) == 1 else 'lines'})"
                for label in labels
            ]
            problem = (
                f"One character speaks under {len(labels)} labels: {_join_and(parts)}. "
                f"Each label gets its own voice, so one person would sound like "
                f"{word(len(labels))} people."
            )
            why = _choice_why(group.canonical, counts, "lines", getattr(group, "source", "ai"), "person")
        else:
            problem = (
                f"One character speaks under {len(labels)} labels: {_join_and(labels)}. "
                f"Each label gets its own voice, so one person would sound like "
                f"{word(len(labels))} people."
            )
            why = f"'{group.canonical}' is the label used most."
    elif spot.startswith("unsure:"):
        labels = [part for part in spot[len("unsure:"):].split("+") if part]
        title = f"{' or '.join(labels)}?"
        sentence = (
            f"The AI was not sure whether {_join_and(labels)} are one person. You decide."
        )
        options, default, reason = (), "", safe_text(first.context)
        problem = f"The AI could not tell whether {_join_and(labels)} are one person."
        why = "If they are, give them one label. If not, leave both."
    elif spot.startswith("veto:"):
        labels = spot[len("veto:"):]
        title = f"{labels}?"
        found = first.found.rstrip(".").replace(" matched to ", " was matched to ", 1)
        sentence = f"{found}. They may be two people."
        options, default, reason = (), "", safe_text(first.context)
        match = re.match(r"(.+?) was matched to (.+?), but both speak in (.+)", found + ".")
        if match:
            person, other, when = match.groups()
            scene = _scene_short(re.match(r"(E\d+ S\d+)", when).group(1)) if re.match(r"(E\d+ S\d+)", when) else when
            problem = (
                f"{person} was matched to {other}, but both speak in {scene}, "
                "so they may be two people."
            )
        else:
            problem = found + "."
        why = "If so, give one of them a new label."
    else:
        title = first.where
        sentence = safe_text(first.found)
        options, default, reason = (), "", safe_text(first.context)
        problem = safe_text(first.found).rstrip(".") + "." if first.found else "Canon could not decide this."
        why = "Read the lines, then decide."
    return Card(
        id=key,
        kind="voice",
        lane=lane,
        title=title,
        sentence=sentence,
        where="voice",
        places=tuple(f.id for f in findings),
        fixable=fixable,
        episodes=episodes,
        how_found=_badge(findings),
        problem=safe_text(problem),
        why=safe_text(why),
        options=options,
        default=default,
        reason=reason,
        group_id=getattr(group, "id", ""),
        findings=tuple(findings),
    )


DOUBT_PLACE = "The place changes across the cut"
DOUBT_NOTES = re.compile(r'The notes name the time \("([^"]+)"\)')


def _time_doubt(findings: list) -> str:
    """Why a day/night flip may be intended, in plain words, or "" when it is surely a mistake.

    Only when every cut on the card is in doubt: one certain cut is enough to show the flip
    is real.
    """
    from .parse import split_heading

    if not findings or any(f.source != "check" for f in findings):
        return ""
    first = findings[0]
    text = first.suggestion or ""
    if DOUBT_PLACE in text:
        parts = str(first.context or "").split(" | ")
        places = [split_heading(part)[1] for part in parts] if len(parts) == 2 else []
        moved = f" ({places[0]} → {places[1]})" if len(places) == 2 and all(places) else ""
        return (
            f" But the place changes{moved}, so time may have passed. If so, this is not "
            "a mistake: leave it."
        )
    notes = DOUBT_NOTES.search(text)
    if notes:
        return (
            f' But the notes mention the light ("{notes.group(1)}"), so the change may be on '
            "purpose. If so, leave it."
        )
    return " If time passes between the two places, this is not a mistake."


def _time_scenes(findings: list) -> list[tuple[str, str]]:
    """The scenes the card is about, in story order, with their time of day."""
    seen: dict[str, str] = {}
    for f in findings:
        left, right = (f.where.split(" -> ") + ["", ""])[:2]
        times = (f.found.split(" -> ") + ["", ""])[:2]
        for label, time in ((left, times[0]), (right, times[1])):
            word_ = time.split(" ")[0] if time else ""
            if label and word_ and label not in seen:
                seen[label] = word_
    return sorted(seen.items(), key=lambda item: _natural_scene(item[0]))


def _natural_scene(label: str) -> tuple[int, int]:
    numbers = [int(n) for n in re.findall(r"\d+", label)]
    return (numbers + [0, 0])[0], (numbers + [0, 0])[1]


def _time_card(key: str, findings: list) -> Card:
    first = findings[0]
    edit = first.edit
    fixable = tuple(f.id for f in findings if is_fixable(f))
    episodes = tuple(sorted({int(f.ep) for f in findings if f.ep}))
    caution = _time_doubt(findings)
    left, right = (first.where.split(" -> ") + ["", ""])[:2]
    left_label, right_label = _scene_short(left), _scene_short(right)
    times = (first.found.split(" -> ") + ["", ""])[:2]
    early = times[0].split(" ")[0] if times[0] else ""
    late = times[1].split(" ")[0] if len(times) > 1 and times[1] else ""
    if edit is not None:
        target = _label_at(edit.at)
        target_short = _scene_short(target)
        before, after = (first.where.split(" -> ") + ["", ""])[:2]
        earlier = first.found.split(" -> ")[0].split(" ")[0]
        sentence = (
            f"{before} is {earlier}. {after} continues the same moment but says {edit.old}. "
            f"Fix: {target} → {edit.new}."
        )
        if len(findings) > 1:
            sentence = (
                f"{word(len(findings)).capitalize()} cuts continue the same moment and flip the time of day. "
                f"Fix: {target} → {edit.new}."
            )
        title = f"{target}: {edit.old} → {edit.new}"
        scenes = _time_scenes(findings)
        if len(findings) > 1 and len(scenes) >= 3:
            listed = _join_and([f"{_scene_short(label)} is {time}" for label, time in scenes])
            problem = (
                f"{listed}, but the script says they are one continuous moment. "
                f"The sky would go from {edit.new.lower()} to {edit.old.lower()} and back."
            )
        elif len(findings) > 1:
            problem = (
                f"{target_short} is {edit.old} between {edit.new} scenes that continue the same moment. "
                f"The sky would go from {edit.new.lower()} to {edit.old.lower()} and back."
            )
        else:
            match = re.search(r'notes say "([^"]+)"', first.suggestion or "")
            if match:
                phrase = match.group(1).lower()
                next_ep = right.split(" ")[0]
                prev_ep = left.split(" ")[0]
                if phrase.startswith(("immediately follows", "directly follows")):
                    lead = f"The notes say {next_ep} {phrase} {prev_ep}"
                else:
                    lead = f"The notes say {next_ep} {phrase} after {prev_ep}"
            else:
                lead = f"The script calls the cut {left_label} → {right_label} continuous"
            problem = (
                f"{lead}, but {left_label} is {early} and {right_label} is {late}. "
                f"The sky would jump from {early.lower()} to {late.lower()} in the same moment."
            )
        both = len(findings) > 1 or "also differs" in (first.suggestion or "")
        matching = [label for label, time in scenes if time == edit.new]
        if both and len(scenes) >= 3 and matching:
            why = (
                f"{word(len(matching)).capitalize()} of the {word(len(scenes))} scenes are {edit.new}, "
                f"so changing only {target_short} makes them all match."
            )
        elif both:
            why = f"Canon suggests {edit.new} to match the scenes on both sides."
        elif target_short == right_label:
            why = f"{target_short} continues {left_label}, which is {edit.new}, so it becomes {edit.new} too."
        else:
            why = f"{target_short} runs straight into {right_label}, which is {edit.new}, so it becomes {edit.new} too."
        if caution:
            why = f"Only if it really is the same moment: {why}"
    else:
        sentence = safe_text(first.found)
        title = first.found.replace(" -> ", " → ")
        target = first.where
        problem = (
            f"{left_label} is {early} and {right_label} is {late}, but the cut continues "
            "the same moment. The picture would jump."
        )
        why = "Check the two headings and edit the one that is wrong."
    return Card(
        id=key,
        kind="time",
        # Code-proven: one certain cut and one shared fix. Ready, like the format card.
        lane="ready" if fixable and any(f.source == "rule" for f in findings) else _lane(findings, fixable),
        title=title,
        sentence=sentence,
        where="seen",
        places=tuple(f.id for f in findings),
        fixable=fixable,
        episodes=episodes,
        how_found=_badge(findings),
        problem=safe_text(problem + caution),
        why=safe_text(why),
        group_id="time",
        findings=tuple(findings),
    )


def _place_card(key: str, findings: list) -> Card:
    """A building named two ways in one moment. With a show-wide majority name the card offers
    the one-word heading fix; without one, a person decides by hand."""
    finding = findings[0]
    found = getattr(finding, "found", "")
    before, after = (found.split(" -> ") + ["", ""])[:2]
    fixable = tuple(f.id for f in findings if is_fixable(f))
    hint = ""
    for f in findings:
        suggestion = getattr(f, "suggestion", "") or ""
        if PLACE_HINT in suggestion:
            hint = suggestion[suggestion.find(PLACE_HINT):]
            break
        if PLACE_WHY in suggestion:
            # "Why by hand: the show uses both names..." -> "The show uses both names..."
            reason = suggestion[suggestion.find(PLACE_WHY) + len(PLACE_WHY):].strip()
            hint = reason[:1].upper() + reason[1:]
            break
    edit = next((f.edit for f in findings if is_fixable(f)), None)
    if edit is not None:
        label = edit.at.removesuffix(".heading").replace(".S", " S")
        side = "on both sides of it" if len(findings) > 1 else "across the cut"
        title = f"{label}: {edit.old} → {edit.new}"
        sentence = (
            f"{label} calls the building {_article(edit.old)} {edit.old}, but the same moment is "
            f"{_article(edit.new)} {edit.new} {side}. Fix: {label} → {edit.new}."
        )
        problem = (
            f"In one continuous moment the building is {_article(edit.old)} {edit.old} in {label} "
            f"and {_article(edit.new)} {edit.new} {side}. The video would draw two different buildings."
        )
        why = hint
    else:
        title = f"{before} or {after}?" if after else found
        sentence = (
            f"The same moment is {_article(before)} {before} before the cut and "
            f"{_article(after)} {after} after it. Pick one and fix the heading."
        )
        problem = (
            f"In one continuous moment the building is {_article(before)} {before} before the cut "
            f"and {_article(after)} {after} after it. The video would draw two different buildings."
        )
        why = hint or (
            "Read the two scenes. If it is one building, use the same name in both headings. "
            "If the characters really go somewhere else, choose 'Not a problem'."
        )
    return Card(
        id=key,
        kind="place",
        # A one-word heading fix the whole show agrees on is code-proven: Ready.
        lane="ready" if fixable else _lane(findings, fixable),
        title=title,
        sentence=safe_text(sentence),
        where="seen",
        places=tuple(f.id for f in findings),
        fixable=fixable,
        episodes=tuple(sorted({int(f.ep) for f in findings if f.ep})),
        how_found=HOW_FOUND["rule"] if fixable else _badge(findings),
        problem=safe_text(problem),
        why=safe_text(why),
        findings=tuple(findings),
    )


def _typo_card(key: str, findings: list) -> Card:
    first = findings[0]
    edit = first.edit
    fixable = tuple(f.id for f in findings if is_fixable(f))
    episodes = tuple(sorted({int(f.ep) for f in findings if f.ep}))
    new = edit.new if edit is not None else first.suggestion
    if len(findings) == 1:
        sentence = (
            f"'{first.found}' in a spoken line "
            f"({_episode_text(first.ep)} {_time_short(first.start)}). Fix: '{new}'."
        )
    else:
        sentence = (
            f"'{first.found}' in {word(len(findings))} spoken lines "
            f"({_episode_text(episodes[0])}–{_episode_text(episodes[-1])}). Fix: '{new}'."
        )
    if first.source == "check":
        sentence += " Dictionary guess. Old words like 'gaol' are real."
    problem = f"'{first.found}' is not an English word, so the voice would say it wrong."
    if first.source == "ai":
        why = f"The AI read the line and suggests '{new}'."
    else:
        why = "Closest dictionary word. Old words like 'gaol' are real, so check first."
    return Card(
        id=key,
        kind="typo",
        lane=_lane(findings, fixable),
        title=f"'{first.found}' → '{new}'",
        sentence=sentence,
        where="heard",
        places=tuple(f.id for f in findings),
        fixable=fixable,
        episodes=episodes,
        how_found=_badge(findings),
        problem=safe_text(problem),
        why=safe_text(why),
        findings=tuple(findings),
    )


def _format_card(key: str, findings: list) -> Card:
    first = findings[0]
    sentence = (
        f"{_episode_text(first.ep)} writes '{first.found}' where other episodes "
        f"write '{first.suggestion}'."
    )
    if len(findings) > 1:
        sentence = (
            f"{_episode_text(first.ep)} writes '{first.found}' in {word(len(findings))} places "
            f"where other episodes write '{first.suggestion}'."
        )
    labels: list[str] = []
    suggestions: list[str] = []
    for finding in findings:
        if finding.found not in labels:
            labels.append(finding.found)
        if finding.suggestion and finding.suggestion not in suggestions:
            suggestions.append(finding.suggestion)
    other = 0
    for finding in findings:
        match = re.search(r"(\d+)\s+episodes?", finding.context or "")
        if match:
            other = max(other, int(match.group(1)))
    others = f"the other {other} episodes" if other else "the other episodes"
    episode = _episode_text(first.ep)
    caps = all(label.isupper() for label in labels)
    if len(labels) == 1:
        if caps:
            problem = (
                f"{episode} writes {labels[0]} in capitals; {others} "
                f"write '{suggestions[0]}'."
            )
        else:
            problem = (
                f"{episode} writes {_quoted_list(labels)} where {others} "
                f"write {_quoted_list(suggestions)}."
            )
    elif caps:
        problem = (
            f"{episode} writes {_join_and(labels)} in capitals; {others} "
            f"write them as {_quoted_list(suggestions)}."
        )
    else:
        problem = (
            f"{episode} writes {_quoted_list(labels)} where {others} "
            f"write {_quoted_list(suggestions)}."
        )
    fixable = tuple(f.id for f in findings if is_fixable(f))
    if fixable:
        why = (
            f"Only the label's capitals change, to match {others}. Tools that read scripts "
            "by these labels would otherwise miss this episode."
        )
    else:
        why = "Tools that read scripts by these labels could miss this episode. It is a one-time edit."
    return Card(
        id=key,
        kind="format",
        lane="ready" if fixable else "hand",
        title=f"{first.found} → {first.suggestion}",
        sentence=sentence,
        where="notes",
        places=tuple(f.id for f in findings),
        fixable=fixable,
        episodes=(int(first.ep),) if first.ep else (),
        how_found=_badge(findings),
        problem=safe_text(problem),
        why=safe_text(why),
        findings=tuple(findings),
    )


def _lane(findings: list, fixable: tuple[str, ...]) -> str:
    if not fixable:
        return "hand"
    if all(f.source == "ai" and f.confidence in ("high", "medium") for f in findings):
        return "ready"
    return "check"


def _card_key(finding) -> str:
    group = getattr(finding, "group", "") or ""
    detector = finding.detector
    if detector in ("names", "speakers"):
        if detector == "names":
            return f"name:{group or finding.id}"
        return f"voice:{group or finding.id}"
    if detector == "joins":
        if group == "time" and is_fixable(finding):
            edit = finding.edit
            return f"time:{edit.at}|{edit.old}|{edit.new}"
        if group == "time":
            return f"time:{finding.id}"
        if is_fixable(finding):
            # Two cuts around one odd heading share one fix, so they share one card.
            edit = finding.edit
            return f"place:{edit.at}|{edit.old}|{edit.new}"
        return f"place:{finding.id}"
    if detector == "spelling":
        return f"typo:{group or finding.found}"
    if detector == "format":
        return f"format:{finding.ep}"
    return f"other:{finding.id}"


def build_cards(result: dict) -> list[Card]:
    """Every finding in exactly one card, lanes sorted: ready, check, hand."""
    findings = list(result.get("findings") or [])
    names = {group.id: group for group in result.get("name_groups") or []}
    speakers = {group.id: group for group in result.get("speaker_groups") or []}
    candidates = {candidate.id: candidate for candidate in result.get("candidates") or []}
    stats = result.get("stats") or {}
    buckets: dict[str, list] = {}
    for finding in findings:
        buckets.setdefault(_card_key(finding), []).append(finding)
    cards = []
    for key, grouped in buckets.items():
        first = grouped[0]
        if first.detector == "names":
            cards.append(_name_card(key, grouped, names, candidates))
        elif first.detector == "speakers":
            cards.append(_voice_card(key, grouped, speakers, stats))
        elif first.detector == "joins":
            if key.startswith("time:"):
                cards.append(_time_card(key, grouped))
            else:
                cards.append(_place_card(key, grouped))
        elif first.detector == "spelling":
            cards.append(_typo_card(key, grouped))
        elif first.detector == "format":
            cards.append(_format_card(key, grouped))
    cards.sort(key=lambda card: (LANES.index(card.lane), -len(card.places), _main_episode(list(card.findings)), card.id))
    return cards


def lanes(cards: list[Card]) -> dict[str, list[Card]]:
    return {lane: [card for card in cards if card.lane == lane] for lane in LANES}


def fixable_places(cards: list[Card], lane: str | None = None) -> list[str]:
    return [
        fid
        for card in cards
        if lane is None or card.lane == lane
        for fid in card.fixable
    ]


def ready_places(cards: list[Card]) -> list[str]:
    return fixable_places(cards, "ready")


def check_places(cards: list[Card]) -> list[str]:
    return fixable_places(cards, "check")


def tick(cards: list[Card], fix: dict[str, bool], lane: str) -> dict[str, bool]:
    """A new decisions map with every fixable place in the lane ticked."""
    updated = dict(fix)
    for card in cards:
        if card.lane == lane:
            for fid in card.fixable:
                updated[fid] = True
    return updated


def status(card: Card, fix: dict[str, bool] | None = None, hand: dict[str, str] | None = None) -> str:
    fix, hand = fix or {}, hand or {}
    choice = hand.get(card.id)
    if choice == "by_hand":
        return "Will fix by hand"
    if choice == "not_a_problem":
        return "Not a problem"
    if not card.fixable:
        return "Not decided"
    ticked = sum(1 for fid in card.fixable if fix.get(fid))
    if ticked:
        return f"Fixing {ticked} of {len(card.fixable)}"
    if all(fid in fix for fid in card.fixable):
        return "Keep as written"
    return "Not decided"


def is_decided(card: Card, fix: dict[str, bool] | None = None, hand: dict[str, str] | None = None) -> bool:
    fix, hand = fix or {}, hand or {}
    if hand.get(card.id):
        return True
    if any(fix.get(fid) for fid in card.fixable):
        return True
    return bool(card.fixable) and all(fid in fix for fid in card.fixable)


def decided_count(cards: list[Card], fix: dict[str, bool] | None = None, hand: dict[str, str] | None = None) -> int:
    return sum(1 for card in cards if is_decided(card, fix, hand))


def will_fix_count(cards: list[Card], fix: dict[str, bool] | None = None) -> int:
    fix = fix or {}
    return sum(1 for card in cards for fid in card.fixable if fix.get(fid))


def progress_text(cards: list[Card], fix: dict[str, bool] | None = None, hand: dict[str, str] | None = None) -> str:
    short = {"ready": "Ready", "check": "Check first", "hand": "Fix by hand"}
    parts = []
    for lane in LANES:
        members = [card for card in cards if card.lane == lane]
        done = sum(1 for card in members if is_decided(card, fix, hand))
        parts.append(f"{short[lane]} {done} of {len(members)}")
    places = will_fix_count(cards, fix)
    parts.append(f"{places} {'place' if places == 1 else 'places'} will be fixed")
    return " · ".join(parts)


def metrics(cards: list[Card]) -> dict[str, int]:
    counts = {"issues": len(cards), "heard": 0, "voice": 0, "seen": 0, "notes": 0}
    for card in cards:
        counts[card.where] += 1
    counts["episodes"] = len({ep for card in cards for ep in card.episodes})
    return counts


def change_rows(
    cards: list[Card],
    fix: dict[str, bool] | None = None,
    choices: dict[str, str] | None = None,
) -> list[dict]:
    """Every ticked place, in card order, as (old -> new) rows for the preview."""
    fix, choices = fix or {}, choices or {}
    rows = []
    for card in cards:
        chosen = choices.get(card.group_id) if card.group_id else None
        for finding in card.findings:
            if finding.id not in card.fixable or not fix.get(finding.id):
                continue
            edit = finding.edit
            new = edit.new
            if chosen and card.default and chosen != card.default:
                tail = edit.new[len(card.default):] if edit.new.startswith(card.default) else ""
                new = chosen + tail
            rows.append(
                {
                    "episode": int(finding.ep),
                    "time": finding.start,
                    "where": finding.where,
                    "where_label": WHERE_LABELS[_severity_of(finding)],
                    "context": finding.context,
                    "was": edit.old,
                    "now": new,
                    "issue": card.title,
                    "kind": card.kind_label,
                    "card": card.id,
                }
            )
    return rows


def issue_rows(
    cards: list[Card],
    fix: dict[str, bool] | None = None,
    choices: dict[str, str] | None = None,
) -> list[dict]:
    """One entry per issue being fixed, with its change rows, in card order."""
    rows = change_rows(cards, fix, choices)
    by_card: dict[str, list[dict]] = {}
    for row in rows:
        by_card.setdefault(row["card"], []).append(row)
    issues = []
    for card in cards:
        selected = by_card.get(card.id)
        if not selected:
            continue
        issues.append(
            {
                "issue": card.title,
                "kind": card.kind_label,
                "places": len(selected),
                "episodes": tuple(sorted({row["episode"] for row in selected if row["episode"]})),
                "rows": selected,
            }
        )
    return issues


def by_hand_rows(cards: list[Card], hand: dict[str, str] | None = None) -> list[dict]:
    hand = hand or {}
    rows = []
    for card in cards:
        if hand.get(card.id) != "by_hand":
            continue
        spot = card.findings[0] if card.findings else None
        rows.append(
            {
                "episode": int(getattr(spot, "ep", 0)),
                "where": getattr(spot, "where", ""),
                "title": card.title,
                "sentence": card.sentence,
                "problem": card.problem,
                "why": card.why,
            }
        )
    return rows


def download_summary(
    cards: list[Card],
    fix: dict[str, bool] | None = None,
    hand: dict[str, str] | None = None,
) -> str:
    rows = change_rows(cards, fix)
    episodes = len({row["episode"] for row in rows if row["episode"]})
    issues = len({row["card"] for row in rows})
    fixed = {row["card"] for row in rows}
    check_left = sum(
        1 for card in cards if card.lane == "check" and card.id not in fixed
    )
    hand_count = sum(1 for card in cards if card.lane == "hand")
    text = (
        f"Fixing {len(rows)} {'place' if len(rows) == 1 else 'places'} in "
        f"{episodes} {'episode' if episodes == 1 else 'episodes'} across "
        f"{issues} {'issue' if issues == 1 else 'issues'}."
    )
    text += (
        f" Not changed: {check_left} check-first and {hand_count} by-hand issues."
    )
    return text + " Your original files are not changed."


def apart_lines(result: dict) -> list[str]:
    """One plain line per kept-apart pair, with no IDs and no spellings shown on a card."""
    shown = {option for card in build_cards(result) for option in card.options}
    grouped: dict[str, list[str]] = {}
    for entry in result.get("apart") or []:
        candidate = entry.get("candidate") or ""
        for spelling in entry.get("spellings") or []:
            if spelling not in grouped.setdefault(candidate, []):
                grouped[candidate].append(spelling)
    lines = []
    for candidate in sorted(grouped):
        spellings = [s for s in grouped[candidate] if s not in shown]
        if len(spellings) < 2:
            continue
        lines.append(
            f"{' · '.join(spellings)}: the AI judged these to be different names. No change."
        )
    return lines


def all_text(cards: list[Card]) -> list[str]:
    """Every displayed card string, for the wording check."""
    text = []
    for card in cards:
        text.extend(
            [
                card.kind_label,
                card.where_label,
                card.title,
                card.sentence,
                card.problem,
                card.why,
                card.how_found,
                card.reason,
            ]
        )
        text.extend(card.options)
        text.append(card.default)
    return [item for item in text if item]


def ai_changes(result: dict, cards: list[Card]) -> list[str]:
    """What the AI did that code alone would not have. Empty for a code-only run.

    Code alone would put every look-alike name, every speaker-label guess and every
    spell-checker hit in Check first. The AI throws some out, confirms others (those become
    one-click Ready to fix) and leaves the ones it is unsure about for a person.
    """
    manifest = result.get("manifest") or {}
    models = manifest.get("model") or []
    if manifest.get("no_model") or not models:
        return []
    parts = []

    apart: dict[str, list[str]] = {}
    for entry in result.get("apart") or []:
        spellings = apart.setdefault(entry.get("candidate") or "", [])
        for spelling in entry.get("spellings") or []:
            if spelling not in spellings:
                spellings.append(spelling)
    sets = [spellings for spellings in apart.values() if len(spellings) >= 2]
    if sets:
        example = " and ".join(sets[0][:2])
        noun = "set" if len(sets) == 1 else "sets"
        parts.append(f"kept {len(sets)} {noun} of look-alike names apart (e.g. {example}: different names)")

    cleared = [v for v in result.get("verdicts") or [] if str(v.get("verdict", "")).lower() != "typo"]
    if cleared:
        word = "word" if len(cleared) == 1 else "words"
        parts.append(f"cleared {len(cleared)} spell-checker {word} as correct (e.g. {cleared[0].get('word', '')})")

    ready = [
        card
        for card in cards
        if card.lane == "ready" and any(f.source == "ai" for f in card.findings)
    ]
    if ready:
        noun = "fix" if len(ready) == 1 else "fixes"
        parts.append(f"confirmed {len(ready)} {noun}, now one click in Ready to fix")

    unsure = [
        card
        for card in cards
        if card.lane == "check"
        and card.findings
        and card.findings[0].detector in ("names", "speakers")
        and all(f.source == "check" for f in card.findings)
    ]
    if unsure:
        parts.append(f"was unsure about {len(unsure)}, left in Check first for you")
    return parts
