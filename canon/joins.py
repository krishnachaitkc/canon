"""D3: scene joins. Code only.

T1 (rule): on a join the script itself calls continuous, the time of day flips between day
and night, and the place carries over. The script contradicts itself, so this is a rule
finding. When the place changes across the cut (a cell, then a corridor) or the notes name a
time of day ("continuing the peaceful evening"), time may really have passed: the same flip is a
check, and a person decides.

L1 (check): on a continuous join, the building is named as two different types of the same
kind of place (cathedral and chapel, cottage and cabin, manor and castle). Moving between two
different places (a barn, then a cottage) is normal, so it is never flagged. Code cannot tell
whether it is one building or two, so a person decides. When the odd name is in a scene
heading and the whole show's headings clearly use the other name, Canon suggests that name.
A person still decides: the heading changes only if they accept the fix.
"""

import re
from collections import Counter
from dataclasses import dataclass

from .edits import word_spans
from .models import Edit, Finding, Scene, Show
from .parse import format_timestamp

DAY = {"DAY", "MORNING", "NOON", "AFTERNOON"}
NIGHT = {"NIGHT", "MIDNIGHT", "PRE-DAWN"}
EDGE = {"DUSK", "DAWN", "EVENING", "TWILIGHT"}

# The episode notes call a join continuous only with these phrases. "Transitions directly
# into the trial" or "cutting directly to" describe the story's order, not real time.
CONTINUOUS_NOTES = re.compile(
    r"\b(?:picks?\s+up|picking\s+up|follows?|following)\s+(?:immediately|directly|right\s+after)\b"
    r"|\b(?:immediately|directly)\s+follows?\b"
    r"|\bpicks?\s+up\s+right\s+after\b",
    re.IGNORECASE,
)
TIME_SKIP = re.compile(
    r"\b(?:morning|next\s+day|later|hours|dawn|the\s+following\s+(?:day|morning|night)|days|weeks|night\s+in)\b",
    re.IGNORECASE,
)

# Kinds of place. A change inside one kind on a continuous join is the slip worth a look.
FAMILIES = {
    "worship": {"cathedral", "chapel", "church", "abbey"},
    "great house": {"manor", "castle", "palace"},
    "small house": {"cottage", "cabin", "hut"},
    "inn": {"tavern", "inn"},
    "barn": {"barn"},
}
TYPE_FAMILY = {word: family for family, words in FAMILIES.items() for word in words}
TYPE_WORD = re.compile(r"\b(" + "|".join(sorted(TYPE_FAMILY)) + r")\b", re.IGNORECASE)

# A place name is suggested only when the show's headings use it this many times as often as
# the odd name, and in at least MIN_USUAL headings. Manor 16 vs castle 6 is too close to call.
MAJORITY = 3
MIN_USUAL = 5
PLACE_HINT = "Canon suggests"
PLACE_WHY = "Why by hand:"

# A whole estate, not one room: sharing it does not mean the cut stays in one place.
CONTAINERS = {"castle", "manor", "palace", "estate", "house"}
PLACE_FILLER = {"int", "ext", "the", "of", "and", "west", "east", "north", "south", "wing", "great", "old"}
# Notes that name the time of day describe the light at the cut, so a flip may be intended.
NOTES_TIME = re.compile(r"\b(?:evening|dusk|twilight|sunset|nightfall|late\s+afternoon)\b", re.IGNORECASE)


def place_words(place: str) -> set[str]:
    """The words that say which room or spot a scene is in.

    Estate words (castle, manor) and the name before them ("RAVENSCAR MANOR") are dropped:
    two rooms of one manor are two places. Owners ("DUCHESS'S BEDCHAMBER") are dropped too.
    """
    words = re.findall(r"[A-Za-z']+", place.lower())
    out = set()
    for i, word in enumerate(words):
        if word in CONTAINERS or word in PLACE_FILLER or len(word) < 3:
            continue
        if word.endswith("'s") or word.endswith("’s"):
            continue
        if i + 1 < len(words) and words[i + 1] in CONTAINERS:
            continue
        out.add(word)
    return out


def place_carries_over(prev: Scene, nxt: Scene) -> bool:
    return bool(place_words(prev.place) & place_words(nxt.place))


def time_class(token: str) -> str | None:
    token = token.upper().strip()
    if token in DAY:
        return "day"
    if token in NIGHT:
        return "night"
    if token in EDGE:
        return "edge"
    return None


def heading_type(scene: Scene) -> str | None:
    found = TYPE_WORD.findall(scene.place)
    return found[-1].lower() if found else None


@dataclass
class Join:
    prev: Scene
    next: Scene
    continuous: bool
    why: str                 # "heading CONTINUOUS" or the notes phrase
    notes: str = ""


def scene_order(show: Show) -> list[Scene]:
    return [scene for episode in show.episodes for scene in sorted(episode.scenes, key=lambda s: s.num)]


def build_joins(show: Show) -> list[Join]:
    notes = {episode.num: episode.continuity for episode in show.episodes}
    scenes = scene_order(show)
    joins = []
    for prev, nxt in zip(scenes, scenes[1:]):
        if nxt.time == "CONTINUOUS":
            joins.append(Join(prev, nxt, True, "heading CONTINUOUS"))
            continue
        if nxt.ep != prev.ep:
            text = notes.get(nxt.ep, "")
            match = CONTINUOUS_NOTES.search(text)
            if match and not TIME_SKIP.search(text):
                joins.append(Join(prev, nxt, True, f'notes say "{match.group(0)}"', text))
                continue
            joins.append(Join(prev, nxt, False, "", text))
            continue
        joins.append(Join(prev, nxt, False, ""))
    return joins


def _label(scene: Scene) -> str:
    return f"E{scene.ep:02d} S{scene.num:02d}"


def _times(n: int) -> str:
    return "1 time" if n == 1 else f"{n} times"


def _a(word: str) -> str:
    return f"{'an' if word[:1] in 'aeiou' else 'a'} {word}"


def _headings(n: int) -> str:
    return "no headings" if n == 0 else ("1 heading" if n == 1 else f"{n} headings")


def _clear_winner(one: str, other: str, heads: Counter) -> bool:
    return heads[one] >= MIN_USUAL and heads[one] >= MAJORITY * heads[other]


def place_fix(
    join: Join, before: str, after: str, heads: Counter, before_from: str = "heading"
) -> tuple[str, Edit | None]:
    """What a place card says and, when it is safe, the heading edit.

    ('Canon suggests ...', edit) when one name clearly wins across the show's scene headings
    and the odd name is in a heading: the edit swaps that one word, and only when the word
    appears there exactly once, so the patch cannot change the wrong word.

    Otherwise ('Why by hand: ...', None): a short reason a person can check. A name taken from
    a scene's description (a church spire seen from a street) is never "corrected": changing
    one word there would not fix the picture, and it may be a different building.
    `before_from` says where the name before the cut came from: heading, description, earlier.
    """
    for odd, usual, scene in ((after, before, join.next), (before, after, join.prev)):
        if heading_type(scene) != odd:
            continue
        if _clear_winner(usual, odd, heads):
            hint = (
                f"{PLACE_HINT} {usual}: the show's scene headings say {usual} {_times(heads[usual])} "
                f"and {odd} {_times(heads[odd])}. If it is one building, change {_label(scene)}'s "
                f"heading to {usual}."
            )
            edit = None
            if len(word_spans(scene.heading, odd)) == 1:
                edit = Edit(at=f"E{scene.ep:02d}.S{scene.num:02d}.heading", old=odd, new=usual)
            return hint, edit

    # No safe one-word fix. Say why, in plain words.
    if _clear_winner(after, before, heads) and before_from != "heading":
        where = f"{_label(join.prev)}'s description" if before_from == "description" else "an earlier scene"
        return (
            f"{PLACE_WHY} headings call it {_a(after)} ({_times(heads[after])}), but {where} calls it "
            f"{_a(before)}. One word can't fix that, so read the scene. If it is a different "
            "building, leave it."
        ), None
    usual, odd = (before, after) if heads[before] >= heads[after] else (after, before)
    counts = f"{usual} in {_headings(heads[usual])}, {odd} in {_headings(heads[odd])}"
    if heads[usual] >= MIN_USUAL:
        return (
            f"{PLACE_WHY} the show uses both names ({counts}), so Canon can't pick one. "
            "The writer decides which it is."
        ), None
    if before_from == "description":
        return (
            f"{PLACE_WHY} {_label(join.prev)}'s description calls it {_a(before)}, but "
            f"{_label(join.next)}'s heading calls it {_a(after)}. Too few scenes to tell which is "
            "right: pick one name and edit that line or heading."
        ), None
    return (
        f"{PLACE_WHY} too few scenes name this place to pick one ({counts}). "
        "Pick one and edit the heading."
    ), None


def place_hint(join: Join, before: str, after: str, heads: Counter) -> str:
    """The 'Canon suggests ...' sentence, or "" when there is no clear majority name."""
    text = place_fix(join, before, after, heads)[0]
    return text if text.startswith(PLACE_HINT) else ""


def find_joins(show: Show) -> list[Finding]:
    joins = build_joins(show)
    beats_by_scene: dict[tuple[int, int], list] = {}
    for episode in show.episodes:
        for beat in episode.beats:
            beats_by_scene.setdefault((beat.ep, beat.scene), []).append(beat)

    # Effective time of day: a scene's own token, else the class of the scene it continues.
    effective: dict[tuple[int, int], str | None] = {}
    # Effective building type: heading, else the last one its descriptions name, else inherited.
    building: dict[tuple[int, int], str | None] = {}
    # Where that type came from: "heading", "description" or "earlier" (inherited).
    building_from: dict[tuple[int, int], str] = {}
    continuous_into: dict[tuple[int, int], Join] = {}
    for join in joins:
        if join.continuous:
            continuous_into[(join.next.ep, join.next.num)] = join

    for scene in scene_order(show):
        key = (scene.ep, scene.num)
        join = continuous_into.get(key)
        own = time_class(scene.time)
        inherited = effective.get((join.prev.ep, join.prev.num)) if join else None
        effective[key] = own or inherited
        described = None
        for beat in beats_by_scene.get(key, []):
            if beat.kind in ("shot", "action"):
                for word in TYPE_WORD.findall(beat.text):
                    described = word.lower()
        inherited_type = building.get((join.prev.ep, join.prev.num)) if join else None
        building[key] = heading_type(scene) or described or inherited_type
        building_from[key] = "heading" if heading_type(scene) else ("description" if described else "earlier")

    findings: list[Finding] = []
    flips = []
    for join in joins:
        if not join.continuous:
            continue
        a = effective.get((join.prev.ep, join.prev.num))
        b = time_class(join.next.time) or effective.get((join.next.ep, join.next.num))
        if {a, b} == {"day", "night"}:
            flips.append(join)

    flipped_into = {(j.next.ep, j.next.num) for j in flips}
    flipped_from = {(j.prev.ep, j.prev.num) for j in flips}
    for join in flips:
        prev_key, next_key = (join.prev.ep, join.prev.num), (join.next.ep, join.next.num)
        odd = []
        if prev_key in flipped_into:
            odd.append(f"{_label(join.prev)} also differs from the scene before it")
        if next_key in flipped_from:
            odd.append(f"{_label(join.next)} also differs from the scene after it")
        # Which heading to change: in A -> B -> C with A agreeing with C, B is the odd one out;
        # otherwise the later scene follows the earlier one.
        if prev_key in flipped_into:
            target, wanted = join.prev, time_class(join.next.time) or effective.get(next_key)
        else:
            target, wanted = join.next, effective.get(prev_key)
        edit = None
        if time_class(target.time) in ("day", "night") and wanted in ("day", "night"):
            edit = Edit(at=f"E{target.ep:02d}.S{target.num:02d}.time", old=target.time, new=wanted.upper())
        # A rule only when the script contradicts itself for sure: the same place on both sides
        # of the cut, and notes that do not name the light. Otherwise a person decides.
        doubt = ""
        if not place_carries_over(join.prev, join.next):
            doubt = "The place changes across the cut, so time may have passed."
        elif join.notes and NOTES_TIME.search(join.notes):
            doubt = f'The notes name the time ("{NOTES_TIME.search(join.notes).group(0)}"), so the change may be intended.'
        suggestion = (
            f"{join.why}, but the time of day flips. "
            + (f"{doubt} Check before fixing." if doubt else "One of these headings is wrong.")
            + (" " + "; ".join(odd) + "." if odd else "")
            + (f" Approving sets {_label(target)} to {edit.new}." if edit else "")
        )
        findings.append(
            Finding(
                detector="joins",
                severity="visible",
                source="check" if doubt else "rule",
                confidence="low" if doubt else "high",
                ep=join.next.ep,
                scene=join.next.num,
                start=format_timestamp(join.next.start),
                where=f"{_label(join.prev)} -> {_label(join.next)}",
                found=(
                    f"{effective.get(prev_key, '').upper()} ({join.prev.time or 'no time'}) -> "
                    f"{(time_class(join.next.time) or effective.get(next_key) or '').upper()} "
                    f"({join.next.time or 'no time'})"
                ),
                suggestion=suggestion,
                context=f"{join.prev.heading} | {join.next.heading}"[:200],
                group="time",
                edit=edit,
            )
        )

    heads = Counter(kind for scene in scene_order(show) if (kind := heading_type(scene)))
    for join in joins:
        if not join.continuous:
            continue
        before = building.get((join.prev.ep, join.prev.num))
        after = heading_type(join.next)
        if not before or not after or before == after:
            continue
        if TYPE_FAMILY[before] != TYPE_FAMILY[after]:
            continue
        hint, edit = place_fix(
            join, before, after, heads, building_from.get((join.prev.ep, join.prev.num), "heading")
        )
        findings.append(
            Finding(
                detector="joins",
                severity="visible",
                source="check",
                ep=join.next.ep,
                scene=join.next.num,
                start=format_timestamp(join.next.start),
                where=f"{_label(join.prev)} -> {_label(join.next)}",
                found=f"{before} -> {after}",
                suggestion=(
                    f"{join.why}: the same moment is a {before} before the cut and a {after} after it. "
                    "If it is one building, use one name."
                    + (f" {hint}" if hint else "")
                ),
                context=f"{join.prev.heading} | {join.next.heading}"[:200],
                group="building",
                edit=edit,
            )
        )
    return findings
