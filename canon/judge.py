"""Judges. The model decides which candidates are one thing; code checks every answer and vetoes.

R3: the model only returns spellings, labels and words copied from its input, plus a verdict.
Every answer is checked; a bad answer is retried once with the problems listed, then the run
fails. R4: two labels that speak in one scene are never one character, whatever the model says.
"""

import hashlib
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from . import llm
from .config import WORKERS, parse_route
from .mentions import HEAD_NOUNS, TITLES, MentionIndex, iter_texts
from .models import Candidate, Edit, Finding, NameGroup, Show, SpeakerGroup, SpeakerStat
from .parse import format_timestamp
from .speakers import core_pairs, personal_names

LOG = logging.getLogger(__name__)
PROMPTS = Path(__file__).resolve().parent / "prompts"
CONFIDENCE = {"high", "medium", "low"}
RANK = {"low": 0, "medium": 1, "high": 2}
ENTITY_TYPES = {"person", "family", "place", "org", "other"}
SNIPPET_CHARS = 160
CO_SPEAKERS_SHOWN = 15


# ---- model answers (lenient strings; code normalizes and checks) ----

class _NameGroupOut(BaseModel):
    spellings: list[str]
    same_entity: bool = False
    entity_type: str = "other"
    canonical: str = ""
    confidence: str = "low"
    reason: str = ""


class _RefersOut(BaseModel):
    spelling: str
    refers_to: str = ""


class NamesOut(BaseModel):
    refers: list[_RefersOut] = []
    groups: list[_NameGroupOut]


class _CharacterOut(BaseModel):
    labels: list[str]
    canonical: str = ""
    intentional: bool = False
    confidence: str = "low"
    reason: str = ""


class SpeakersOut(BaseModel):
    characters: list[_CharacterOut] = []


class _WordOut(BaseModel):
    word: str
    verdict: str
    correction: str = ""
    reason: str = ""


class SpellingOut(BaseModel):
    words: list[_WordOut]


@dataclass
class ModelSpec:
    routes: list[str]
    base_url: str | None = None
    api_key_env: str | None = None
    record_dir: Path | None = None
    reasoning: str | None = None
    extra: dict | None = None

    def workers(self) -> int:
        provider, _ = parse_route(self.routes[0])
        return WORKERS.get(provider, 1)


def prompt_text(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text(encoding="utf-8").strip()


def _record(spec: ModelSpec, prompt: str, result: BaseModel) -> None:
    if spec.record_dir is None:
        return
    spec.record_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((prompt + llm.JSON_RULE).encode()).hexdigest()
    (spec.record_dir / f"{digest}.json").write_text(result.model_dump_json(indent=1), encoding="utf-8")


def ask(stage: str, prompt: str, schema, spec: ModelSpec, check) -> BaseModel:
    """Call the model, check the answer, retry once with the problems listed, else fail."""
    current = prompt
    for attempt in (1, 2):
        result = llm.generate(
            stage,
            current,
            schema,
            models=spec.routes,
            base_url=spec.base_url,
            api_key_env=spec.api_key_env,
            extra=spec.extra,
            reasoning=spec.reasoning,
        )
        _record(spec, current, result)
        problems = check(result)
        if not problems:
            return result
        LOG.warning("%s answer failed its check (attempt %d): %s", stage, attempt, problems)
        current = (
            prompt
            + "\n\nYour previous answer had these problems:\n- "
            + "\n- ".join(problems)
            + "\nReturn the corrected JSON."
        )
    raise llm.LLMFailed(
        f"{stage}: the answer failed its check twice: {problems}",
        kind="response",
        detail="; ".join(problems),
        hint="Run again. If it repeats, switch models or run Code only.",
    )


def _match(value: str, allowed: list[str]) -> str | None:
    """Exact match, or the one allowed value that differs only in case."""
    if value in allowed:
        return value
    folded = [a for a in allowed if a.casefold() == value.strip().casefold()]
    return folded[0] if len(folded) == 1 else None


def _norm(value: str, allowed: set[str], default: str) -> str:
    value = (value or "").strip().lower()
    return value if value in allowed else default


# ---- D1: names ----

def _window(text: str, start: int, length: int) -> str:
    pad = max(0, (SNIPPET_CHARS - length) // 2)
    left, right = max(0, start - pad), min(len(text), start + length + pad)
    return ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")


CONTEXT_LINE_CHARS = 120


def dialogue_neighbors(show: Show) -> dict[str, tuple]:
    """For every spoken line, the spoken lines just before and after it in the same scene."""
    out = {}
    for episode in show.episodes:
        lines = [b for b in episode.beats if b.kind == "line"]
        for i, beat in enumerate(lines):
            before = lines[i - 1] if i > 0 and lines[i - 1].scene == beat.scene else None
            after = lines[i + 1] if i + 1 < len(lines) and lines[i + 1].scene == beat.scene else None
            out[beat.id] = (before, after)
    return out


def _context_line(beat) -> str:
    text = beat.text.strip()
    if len(text) > CONTEXT_LINE_CHARS:
        text = text[: CONTEXT_LINE_CHARS - 1].rstrip() + "\u2026"
    return f"{beat.speaker}: {text}"


def name_prompt(
    candidate: Candidate,
    index: MentionIndex,
    texts: dict[str, str],
    neighbors: dict[str, tuple] | None = None,
) -> tuple[str, dict[str, str]]:
    """Build the prompt for one candidate. Returns (prompt, display spelling -> key).

    A spoken snippet also shows the line before and after it: a one-line mention such as
    "The transfer of Ravensgar." only makes sense with its exchange around it.
    """
    by_key = index.by_key()
    display_to_key = {index.display[key]: key for key in candidate.keys}
    lines = [prompt_text("names"), "", "Why code put these together:"]
    for a, b, rule in candidate.links:
        lines.append(f"  {index.display[a]} and {index.display[b]}: {rule}")
    lines += ["", "Spellings:"]
    number = 0
    for display in candidate.spellings:                # most mentioned first
        key = display_to_key[display]
        mentions = sorted(by_key[key], key=lambda m: (m.ep, m.scene, m.start, m.char_start))
        picks = [mentions[0]]
        spoken = [m for m in mentions if m.kind == "spoken"]
        for extra in (spoken[0] if spoken else None, mentions[-1]):
            if extra is not None and extra not in picks:
                picks.append(extra)
        before, after = Counter(), Counter()
        for m in mentions:
            text = texts.get(m.beat_id, "")
            prev = re.search(r"([A-Z][a-z]+)[ \t]+$", text[: m.char_start])
            if prev:
                before[prev.group(1)] += 1
            nxt = re.match(r"[ \t]+([A-Za-z]+)", text[m.char_start + len(m.surface):])
            if nxt and (nxt.group(1)[0].isupper() or nxt.group(1).lower() in HEAD_NOUNS):
                after[nxt.group(1)] += 1
        context = []
        if before:
            context.append("Before it: " + ", ".join(f"{w} x{n}" for w, n in before.most_common(3)) + ".")
        if after:
            context.append("After it: " + ", ".join(f"{w} x{n}" for w, n in after.most_common(3)) + ".")
        lines.append(
            f'Spelling "{display}": {candidate.spellings[display]} mentions, '
            f"{candidate.spoken.get(display, 0)} spoken. " + " ".join(context)
        )
        for m in picks:
            number += 1
            where = f"E{m.ep:02d} {m.kind}" + (f" {m.speaker}" if m.kind == "spoken" and m.speaker else "")
            snippet = _window(texts.get(m.beat_id, ""), m.char_start, len(m.surface))
            lines.append(f"  [{number}] {where}: {snippet}")
            if m.kind == "spoken" and neighbors and m.beat_id in neighbors:
                before, after = neighbors[m.beat_id]
                if before is not None:
                    lines.append(f"      line before: {_context_line(before)}")
                if after is not None:
                    lines.append(f"      line after: {_context_line(after)}")
    return "\n".join(lines), display_to_key


def _check_names(spellings: list[str]):
    def check(out: NamesOut) -> list[str]:
        problems, seen = [], Counter()
        for group in out.groups:
            fixed = []
            for value in group.spellings:
                match = _match(value, spellings)
                if match is None:
                    problems.append(f'"{value}" is not one of the spellings given')
                else:
                    fixed.append(match)
                    seen[match] += 1
            if group.same_entity and len(fixed) >= 2 and _match(group.canonical, fixed) is None:
                problems.append(f'canonical "{group.canonical}" is not in its group {fixed}')
        for value in spellings:
            if seen[value] == 0:
                problems.append(f'"{value}" is missing: every spelling must appear in exactly one group')
            elif seen[value] > 1:
                problems.append(f'"{value}" appears in {seen[value]} groups; it must appear in exactly one')
        return problems

    return check


def _normalize_names(out: NamesOut, spellings: list[str]) -> None:
    """After the check passed: copy each spelling exactly as given (only case can differ)."""
    for group in out.groups:
        group.spellings = [_match(value, spellings) for value in group.spellings]
        if group.same_entity and len(group.spellings) >= 2:
            group.canonical = _match(group.canonical, group.spellings)


def judge_names(
    candidates: list[Candidate], index: MentionIndex, show: Show, spec: ModelSpec
) -> tuple[list[NameGroup], list[dict], list[Finding]]:
    texts = {t.beat_id: t.text for t in iter_texts(show)}
    neighbors = dialogue_neighbors(show)
    prompts = {}
    for candidate in candidates:
        prompts[candidate.id] = name_prompt(candidate, index, texts, neighbors)

    def one(job: tuple[str, int]):
        cid, attempt = job
        prompt, _ = prompts[cid]
        if attempt > 1:
            prompt += f"\n\n(Independent check {attempt} of {NAME_TRIES}.)"
        spellings = list(by_id[cid].spellings)
        try:
            out = ask("names", prompt, NamesOut, spec, _check_names(spellings))
        except llm.LLMFailed as exc:
            LOG.warning("names %s try %d failed: %s", cid, attempt, exc)
            if exc.kind in FATAL_KINDS:
                raise
            return None, exc
        _normalize_names(out, spellings)
        return out, None

    by_id = {candidate.id: candidate for candidate in candidates}
    jobs = [(cid, attempt) for cid in sorted(by_id) for attempt in range(1, NAME_TRIES + 1)]
    answers = llm.run_many("names", jobs, one, spec.workers(), enough=_agreed_names)
    groups, apart, checks = [], [], []
    for candidate in candidates:
        _, display_to_key = prompts[candidate.id]
        # A try left out because two others already agreed is simply not counted.
        outcomes = [answers.get((candidate.id, a), (None, None)) for a in range(1, NAME_TRIES + 1)]
        tries = [out for out, _ in outcomes if out is not None]
        failures = [exc for out, exc in outcomes if out is None and exc is not None]
        need = NAME_TRIES // 2 + 1
        if len(tries) < need:
            cause = f" First error: {failures[0]}" if failures else ""
            detail = " | ".join(
                dict.fromkeys(
                    (getattr(exc, "detail", "") or str(exc)).strip() for exc in failures
                )
            )
            raise llm.LLMFailed(
                f"names {candidate.id}: only {len(tries)} of {NAME_TRIES} tries gave a usable "
                f"answer; need {need}.{cause}",
                kind="response",
                route=getattr(failures[0], "route", None) if failures else None,
                detail=detail,
                hint="Run again. If it repeats, switch models or run Code only.",
            )
        out = majority(tries, list(candidate.spellings))
        number = 0
        for g in out.groups:
            unsure = _norm(g.confidence, CONFIDENCE, "low") == "low"
            if g.same_entity and len(g.spellings) >= 2 and unsure:
                # The model is unsure: a person decides (R5).
                spoken = sum(candidate.spoken.get(s, 0) for s in g.spellings)
                checks.append(
                    Finding(
                        detector="names",
                        severity="audible" if spoken else "visible",
                        source="check",
                        confidence="low",
                        ep=0,
                        scene=0,
                        start="00:00.00",
                        where=candidate.id,
                        found=" / ".join(g.spellings),
                        suggestion="The model is unsure these are one name. Check the snippets in the report.",
                        context=g.reason.strip()[:70],
                        group=f"names:{candidate.id}",
                    )
                )
                continue
            if g.same_entity and len(g.spellings) >= 2:
                number += 1
                groups.append(
                    NameGroup(
                        id=f"{candidate.id}.{number}",
                        candidate=candidate.id,
                        spellings=g.spellings,
                        keys=[display_to_key[s] for s in g.spellings],
                        canonical=g.canonical,
                        same_entity=True,
                        entity_type=_norm(g.entity_type, ENTITY_TYPES, "other"),
                        confidence=_norm(g.confidence, CONFIDENCE, "low"),
                        reason=g.reason.strip(),
                        source="ai",
                    )
                )
            else:
                apart.append(
                    {"candidate": candidate.id, "spellings": g.spellings, "reason": g.reason.strip()}
                )
    return groups, apart, checks


NAME_TRIES = 3
FATAL_KINDS = {"auth", "config", "balance"}


def _pairs(out: NamesOut) -> frozenset:
    """The spelling pairs one answer puts together: what the majority vote counts."""
    pairs = set()
    for g in out.groups:
        if g.same_entity and len(g.spellings) >= 2:
            names = sorted(g.spellings)
            pairs |= {(a, b) for i, a in enumerate(names) for b in names[i + 1:]}
    return frozenset(pairs)


def _agreed_names(results: dict) -> set:
    """Jobs no longer needed: once two tries for a name give the same pairs, the vote is
    decided (pairs need 2 of 3 votes), so the third try cannot change the result."""
    by_cid: dict[str, Counter] = defaultdict(Counter)
    for (cid, _attempt), (out, _exc) in results.items():
        if out is not None:
            by_cid[cid][_pairs(out)] += 1
    return {
        (cid, attempt)
        for cid, votes in by_cid.items()
        if votes and max(votes.values()) >= 2
        for attempt in range(1, NAME_TRIES + 1)
    }


def majority(tries: list[NamesOut], spellings: list[str]) -> NamesOut:
    """Combine independent answers: two spellings are one name only if most tries say so.

    A group every try agrees on keeps the tries' lowest confidence; a group that only a
    majority agrees on is at most medium. Reasons and canonicals come from the tries that
    made exactly that group, else from any try that put its spellings together.
    """
    need = len(tries) // 2 + 1
    together = Counter()
    for out in tries:
        for g in out.groups:
            if g.same_entity and len(g.spellings) >= 2:
                for i, a in enumerate(sorted(g.spellings)):
                    for b in sorted(g.spellings)[i + 1:]:
                        together[(a, b)] += 1
    parent = {s: s for s in spellings}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (a, b), votes in sorted(together.items()):
        if votes >= need:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list[str]] = defaultdict(list)
    for s in spellings:
        members[find(s)].append(s)

    combined = []
    for group in members.values():
        group_set = set(group)
        if len(group) == 1:
            combined.append(_NameGroupOut(spellings=group, same_entity=False, reason="kept apart by most tries"))
            continue
        exact = [g for out in tries for g in out.groups if set(g.spellings) == group_set and g.same_entity]
        overlapping = [
            g for out in tries for g in out.groups if g.same_entity and len(set(g.spellings) & group_set) >= 2
        ]
        source = exact or overlapping
        canonicals = Counter(g.canonical for g in source if g.canonical in group_set)
        canonical = sorted(canonicals.items(), key=lambda kv: (-kv[1], spellings.index(kv[0])))[0][0] if canonicals else group[0]
        lowest = min((_norm(g.confidence, CONFIDENCE, "low") for g in source), key=RANK.get, default="low")
        confidence = lowest if len(exact) == len(tries) else min(lowest, "medium", key=RANK.get)
        types = Counter(_norm(g.entity_type, ENTITY_TYPES, "other") for g in source)
        combined.append(
            _NameGroupOut(
                spellings=group,
                same_entity=True,
                entity_type=types.most_common(1)[0][0] if types else "other",
                canonical=canonical,
                confidence=confidence,
                reason=(source[0].reason.strip() if source else "")
                + f" ({len(exact)} of {len(tries)} tries made exactly this group)",
            )
        )
    return NamesOut(groups=combined)


def code_names(candidates: list[Candidate], index: MentionIndex) -> list[NameGroup]:
    """No model: each candidate is one group; canonical has the most mentions (then spoken, then earliest)."""
    by_key = index.by_key()
    groups = []
    for candidate in candidates:
        display_to_key = {index.display[key]: key for key in candidate.keys}

        def rank(display):
            mentions = by_key[display_to_key[display]]
            first = min((m.ep, m.start) for m in mentions)
            return (-candidate.spellings[display], -candidate.spoken.get(display, 0), first)

        spellings = sorted(candidate.spellings, key=rank)
        groups.append(
            NameGroup(
                id=f"{candidate.id}.1",
                candidate=candidate.id,
                spellings=spellings,
                keys=[display_to_key[s] for s in spellings],
                canonical=spellings[0],
                same_entity=True,
                confidence="low",
                reason="code only: similar spellings, not judged",
                source="code",
            )
        )
    return groups


# ---- D2: speakers ----

def _ranges(episodes: list[int]) -> str:
    parts, start, prev = [], None, None
    for ep in episodes:
        if start is None:
            start = prev = ep
        elif ep == prev + 1:
            prev = ep
        else:
            parts.append(f"E{start}" if start == prev else f"E{start}-{prev}")
            start = prev = ep
    if start is not None:
        parts.append(f"E{start}" if start == prev else f"E{start}-{prev}")
    return ", ".join(parts)


def speaker_prompt(stats: dict[str, SpeakerStat]) -> str:
    lines = [prompt_text("speakers"), "", "Speaker labels:"]
    for label in sorted(stats, key=lambda l: (-stats[l].lines, l)):
        s = stats[label]
        on_screen = ", ".join(f"{name} x{n}" for name, n in s.camera_names) or "no named person"
        others = sorted(s.co_speakers)
        shared = ", ".join(others[:CO_SPEAKERS_SHOWN]) + (
            f" and {len(others) - CO_SPEAKERS_SHOWN} more" if len(others) > CO_SPEAKERS_SHOWN else ""
        )
        lines.append(
            f'LABEL "{label}": {s.lines} lines in {_ranges(s.episodes)}. On screen while it speaks: {on_screen}.'
        )
        lines.append(f"  Shares scenes with: {shared or 'nobody'}.")
        lines.append("  Lines: " + " | ".join(s.samples))
        for sentence in s.named_in:
            lines.append(f"  A sentence mentioning it with a named person: {sentence}")
    return "\n".join(lines)


def _check_speakers(labels: list[str]):
    def check(out: SpeakersOut) -> list[str]:
        problems, seen = [], Counter()
        for character in out.characters:
            fixed = []
            for value in character.labels:
                match = _match(value, labels)
                if match is None:
                    problems.append(f'"{value}" is not one of the labels given')
                else:
                    fixed.append(match)
                    seen[match] += 1
            if len(fixed) < 2:
                problems.append(f"a character needs two or more labels: {fixed}")
        return problems

    return check


def _normalize_speakers(out: SpeakersOut, labels: list[str]) -> None:
    for character in out.characters:
        character.labels = [_match(value, labels) for value in character.labels]
        canonical = _match(character.canonical, character.labels)
        if canonical is None and character.canonical.strip():
            character.reason = (
                f"{character.reason.strip()} (model suggested the name "
                f"\"{character.canonical.strip()}\"; the label with most lines is kept)"
            ).strip()
        character.canonical = canonical or ""


def co_speaking_scenes(show: Show) -> dict[frozenset, str]:
    """For every pair of labels that speak in one scene, where they first do: 'E41 S01 00:34.80'."""
    first_line: dict[tuple[int, int], dict[str, float]] = defaultdict(dict)
    for episode in show.episodes:
        for beat in episode.beats:
            if beat.kind == "line" and beat.speaker:
                seen = first_line[(beat.ep, beat.scene)]
                seen.setdefault(beat.speaker, beat.start)
    out: dict[frozenset, str] = {}
    for (ep, scene) in sorted(first_line):
        labels = first_line[(ep, scene)]
        names = sorted(labels)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                pair = frozenset((a, b))
                if pair not in out:
                    when = max(labels[a], labels[b])
                    out[pair] = f"E{ep:02d} S{scene:02d} {format_timestamp(when)}"
    return out


def apply_veto(
    labels: list[str], stats: dict[str, SpeakerStat], co: dict[frozenset, str]
) -> tuple[list[list[str]], list[tuple[str, str, str]]]:
    """Split a proposed character so no two co-speaking labels stay together."""
    order = sorted(labels, key=lambda l: (-stats[l].lines, l))
    components: list[list[str]] = []
    for label in order:
        for component in components:
            if not any(frozenset((label, other)) in co for other in component):
                component.append(label)
                break
        else:
            components.append([label])
    vetoed = [
        (a, b, co[frozenset((a, b))])
        for i, a in enumerate(order)
        for b in order[i + 1:]
        if frozenset((a, b)) in co
    ]
    return components, vetoed


def _speaker_groups(
    proposals: list[tuple[list[str], str, bool, str, str, str]],
    stats: dict[str, SpeakerStat],
    co: dict[frozenset, str],
) -> tuple[list[SpeakerGroup], list[Finding]]:
    """proposals: (labels, canonical, intentional, confidence, reason, source)."""
    groups, checks = [], []
    for labels, canonical, intentional, confidence, reason, source in proposals:
        components, vetoed = apply_veto(labels, stats, co)
        if source == "ai" and confidence == "low":
            # The model is unsure: a person decides (R5). The veto still runs first (R4), so a
            # person is never asked whether two labels that speak in one scene are one person.
            for a, b, where in vetoed:
                LOG.info("veto on an unsure speaker group: %s and %s both speak in %s", a, b, where)
            for component in components:
                if len(component) < 2:
                    continue
                part = sorted(component)
                first = min(part, key=lambda l: (stats[l].episodes[0], l))
                checks.append(
                    Finding(
                        detector="speakers",
                        severity="voice",
                        source="check",
                        confidence="low",
                        ep=stats[first].episodes[0],
                        scene=0,
                        start="00:00.00",
                        where=" / ".join(part),
                        found=f"{' and '.join(part)} may be one character",
                        suggestion="The model is unsure. If they are one person, give them one voice.",
                        context=reason[:70],
                        group="unsure:" + "+".join(part),
                    )
                )
            continue
        for component in components:
            if len(component) < 2:
                continue
            chosen = canonical if canonical in component else max(component, key=lambda l: (stats[l].lines, l))
            groups.append(
                SpeakerGroup(
                    id="",
                    labels=component,
                    canonical=chosen,
                    intentional=intentional,
                    confidence=confidence,
                    reason=reason,
                    source=source,
                    vetoed=[v for v in vetoed if v[0] in component or v[1] in component],
                )
            )
        if vetoed and confidence == "high" and source == "ai":
            for a, b, where in vetoed:
                suspect, other = sorted((a, b), key=lambda l: (stats[l].lines, l))
                parts = re.match(r"E(\d+) S(\d+) (\S+)", where)
                ep, scene = int(parts.group(1)), int(parts.group(2))
                checks.append(
                    Finding(
                        detector="speakers",
                        severity="voice",
                        source="check",
                        ep=ep,
                        scene=scene,
                        start=parts.group(3),
                        where=suspect,
                        found=f"{suspect} matched to {other}, but both speak in {where}",
                        suggestion=(
                            f"{suspect} may be two different people. If so, give the one in "
                            f"E{ep:02d} S{scene:02d} its own label."
                        ),
                        context=reason[:70],
                        group=f"veto:{suspect}",
                    )
                )
    groups.sort(key=lambda g: (-sum(stats[l].lines for l in g.labels), g.canonical))
    for number, group in enumerate(groups, 1):
        group.id = f"S{number:03d}"
    return groups, checks


def judge_speakers(
    stats: dict[str, SpeakerStat], show: Show, spec: ModelSpec
) -> tuple[list[SpeakerGroup], list[Finding]]:
    out = llm.run_one(
        "speakers",
        lambda: ask("speakers", speaker_prompt(stats), SpeakersOut, spec, _check_speakers(sorted(stats))),
    )
    _normalize_speakers(out, sorted(stats))
    return _speaker_groups(merge_overlaps(out.characters), stats, co_speaking_scenes(show))


def merge_overlaps(characters: list[_CharacterOut]) -> list[tuple]:
    """Characters that share a label are one character. Merge them, keeping the least confident
    rating (so an unsure link still goes to a person), any intentional flag, and every reason."""
    parent = list(range(len(characters)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: dict[str, int] = {}
    for i, character in enumerate(characters):
        for label in character.labels:
            if label in owner:
                a, b = find(owner[label]), find(i)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[label] = i
    merged: dict[int, list[_CharacterOut]] = {}
    for i, character in enumerate(characters):
        merged.setdefault(find(i), []).append(character)
    proposals = []
    for members in merged.values():
        labels = sorted({label for c in members for label in c.labels})
        confidence = min((_norm(c.confidence, CONFIDENCE, "low") for c in members), key=RANK.get)
        canonical = next((c.canonical for c in members if c.canonical), "")
        reason = " / ".join(c.reason.strip() for c in members if c.reason.strip())
        if len(members) > 1:
            reason = f"{reason} (merged {len(members)} overlapping answers)"
        intentional = any(c.intentional for c in members)
        if intentional and shares_a_name(labels):
            # LORD EDMUND and EDMUND share a name, so nothing is hidden: it is a title, and the
            # labels should become one. A disguise (HOODED FIGURE, later MARGARET) shares none.
            intentional = False
            reason = f"{reason} (Canon: the labels share a name, so this is not a disguise)"
        proposals.append((labels, canonical, intentional, confidence, reason, "ai"))
    return proposals


_NOT_NAMES = {"THE", "A", "AN", "OF", "AND"}


def shares_a_name(labels: list[str]) -> bool:
    """True when every label has a word in common, e.g. EDMUND and LORD EDMUND."""
    words = [set(re.findall(r"[A-Z0-9']+", label.upper())) - _NOT_NAMES for label in labels]
    return bool(words) and bool(set.intersection(*words))


def code_speakers(stats: dict[str, SpeakerStat], show: Show) -> tuple[list[SpeakerGroup], list[Finding]]:
    """No model: labels that share an identifying word, then the veto."""
    parent = {label: label for label in stats}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    reasons = defaultdict(list)
    for a, b, why in core_pairs(stats):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
        reasons[min(ra, rb)].append(why)
    members = defaultdict(list)
    for label in stats:
        members[find(label)].append(label)
    proposals = [
        (sorted(labels), "", False, "low", "code only: " + "; ".join(sorted(set(reasons[root]))), "code")
        for root, labels in sorted(members.items())
        if len(labels) >= 2
    ]
    return _speaker_groups(proposals, stats, co_speaking_scenes(show))


# ---- D2b: who a role label is, episode by episode ----
#
# The speaker judge sees every label at once, with two sample lines each. That misses a role
# label that is a named character only by the story (the maid's brother is the boy another
# character calls her brother), and a role label that is two people in two episodes. This
# stage asks about one role label at a time, episode by episode, with the story around it.
# Code checks every answer, applies the co-speaking veto per episode (R4), and every result
# is a check: a person decides.

IDENTITY_MIN_LINES = 2
IDENTITY_TRIES = 3                 # like the name judge: a verdict needs a majority of tries
IDENTITY_EPISODES = 12
IDENTITY_LINES = 6
IDENTITY_NAMES = 4
IDENTITY_MENTIONS = 2
ROLE_MENTIONS = 3
SUMMARY_CHARS = 400
NONE = "NONE"
ANOTHER = "another person"


class _WhoOut(BaseModel):
    episode: int | str
    label: str = ""
    confidence: str = "low"
    reason: str = ""


class IdentityOut(BaseModel):
    episodes: list[_WhoOut] = []


def role_labels(stats: dict[str, SpeakerStat]) -> list[str]:
    """Labels that name a role, not a person: no identifying word is a character's name."""
    people = personal_names(sorted(stats))
    return sorted(
        label
        for label, stat in stats.items()
        if stat.lines >= IDENTITY_MIN_LINES and not (set(stat.core) & people)
    )


def role_sentences(label: str, show: Show, people: set[str]) -> list[tuple[int, str]]:
    """Sentences anywhere in the show where the label's role word (PRIEST: "priest",
    "priestly") stands next to a character's name: where a script says who a role is."""
    words = re.findall(r"[A-Za-z]+", re.split(r"['’]S\b", label, flags=re.IGNORECASE)[-1])
    if not words or words[-1].lower() in TITLES:
        return []                                 # "Lord" stands before every lord's name
    head = re.compile(rf"\b{re.escape(words[-1].lower())}\w*", re.IGNORECASE)
    names = [re.compile(rf"\b{re.escape(p)}\b") for p in people]
    out = []
    for episode in show.episodes:
        texts = [("", episode.logline), ("", episode.continuity)] + [
            (f"{b.speaker}: " if b.kind == "line" and b.speaker else "", b.text)
            for b in episode.beats
            if b.speaker != label
        ]
        for prefix, text in texts:
            for sentence in re.split(r"(?<=[.!?])\s+", text or ""):
                if head.search(sentence) and any(n.search(sentence) for n in names):
                    out.append((episode.num, _short(prefix + sentence, 200)))
    return out


def _short(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def identity_prompt(label: str, stats: dict[str, SpeakerStat], show: Show, index: MentionIndex) -> tuple[str, list[int]]:
    """One role label, every episode it speaks in, and the story around each. Cut by code."""
    episodes = {e.num: e for e in show.episodes}
    neighbors = dialogue_neighbors(show)
    keys_in_beat: dict[str, list[str]] = defaultdict(list)
    for mention in index.mentions:
        keys_in_beat[mention.beat_id].append(mention.key)
    by_key = index.by_key()
    texts = {t.beat_id: t.text for t in iter_texts(show)}
    people = {index.display.get(p, p.title()) for p in personal_names(sorted(stats))}
    own_words = {w.casefold() for w in re.findall(r"[A-Za-z]+", label)}
    role_lines = role_sentences(label, show, people)
    mention_count = {key: len(found) for key, found in by_key.items()}

    lines = [prompt_text("identity"), "", f'Role label: "{label}"', "", "Other labels in the show:"]
    for other in sorted(stats, key=lambda l: (-stats[l].lines, l)):
        if other != label:
            lines.append(f'  "{other}": {stats[other].lines} lines in {_ranges(stats[other].episodes)}')

    asked = stats[label].episodes[:IDENTITY_EPISODES]
    for ep in asked:
        episode = episodes[ep]
        lines += ["", f"Episode {ep}"]
        if episode.logline:
            lines.append(f"  Summary: {_short(episode.logline, SUMMARY_CHARS)}")
        if episode.continuity:
            lines.append(f"  Notes: {_short(episode.continuity, SUMMARY_CHARS)}")
        following = episodes.get(ep + 1)
        if following is not None and following.logline:
            lines.append(f"  Next episode's summary: {_short(following.logline, SUMMARY_CHARS)}")

        own = [b for b in episode.beats if b.kind == "line" and b.speaker == label]
        with_names = [b for b in own if keys_in_beat.get(b.id)]
        picks = with_names[: IDENTITY_LINES - 2]
        for beat in own:
            if len(picks) >= IDENTITY_LINES:
                break
            if beat not in picks:
                picks.append(beat)
        picks.sort(key=lambda b: (b.scene, b.start))
        lines.append(f"  Its lines ({len(own)} in this episode):")
        heard_keys: list[str] = []
        for beat in picks:
            lines.append(f"    S{beat.scene:02d} {format_timestamp(beat.start)} {_context_line(beat)}")
            # What the camera shows while it speaks: an off-screen voice over a shot of "the
            # matriarch" is the matriarch, whoever else is named in the scene.
            shown = next(
                (
                    v
                    for v in episode.beats
                    if v.kind in ("shot", "action") and v.scene == beat.scene and v.start < beat.end and beat.start < v.end
                ),
                None,
            )
            if shown is not None:
                lines.append(f"      on screen: {_short(shown.text, CONTEXT_LINE_CHARS)}")
            before, after = neighbors.get(beat.id, (None, None))
            if before is not None:
                lines.append(f"      line before: {_context_line(before)}")
            if after is not None:
                lines.append(f"      line after: {_context_line(after)}")
            for b in (before, beat, after):
                if b is not None:
                    heard_keys += keys_in_beat.get(b.id, [])

        scenes = {b.scene for b in own}
        partners = sorted(
            {b.speaker for b in episode.beats if b.kind == "line" and b.scene in scenes and b.speaker and b.speaker != label}
        )
        lines.append(f"  Others speaking in its scenes: {', '.join(partners) or 'nobody'}.")

        on_screen: Counter = Counter()
        for line in own:
            for visual in episode.beats:
                if (
                    visual.kind in ("shot", "action")
                    and visual.scene == line.scene
                    and visual.start < line.end
                    and line.start < visual.end
                ):
                    on_screen.update(p for p in people if re.search(rf"\b{re.escape(p)}\b", visual.text))
        if on_screen:
            lines.append(
                "  Named on screen while it speaks: "
                + ", ".join(f"{name} x{n}" for name, n in on_screen.most_common(3))
                + "."
            )

        # Only sentences that name someone outside its scenes help: the people it talks to are
        # not who it is. One sentence per episode, nearest first.
        scenes_here = {b.scene for b in own}
        partner_words = {
            w.casefold()
            for b in episode.beats
            if b.kind == "line" and b.scene in scenes_here and b.speaker and b.speaker != label
            for w in re.findall(r"[A-Za-z]+", b.speaker)
        }
        outsiders = [p for p in people if p.casefold() not in partner_words]

        def rarity(sentence: str) -> int:
            # The lead is named everywhere and says little; a rarely named character says more.
            hits = [mention_count.get(p.casefold(), 0) for p in outsiders if re.search(rf"\b{re.escape(p)}\b", sentence)]
            return min(hits) if hits else -1

        nearby, used = [], set()
        ranked = sorted(
            ((other, sentence, rarity(sentence)) for other, sentence in set(role_lines) if other != ep),
            key=lambda item: (abs(item[0] - ep), item[2], item[0], item[1]),
        )
        for other, sentence, rare in ranked:
            if other in used or rare < 0:
                continue
            nearby.append((other, sentence))
            used.add(other)
            if len(nearby) == ROLE_MENTIONS:
                break
        for other, sentence in nearby:
            lines.append(f"  Elsewhere, its role word next to a name: E{other:02d}: {sentence}")

        named = [k for k, _ in Counter(heard_keys).most_common() if k not in own_words][:IDENTITY_NAMES]
        for key in named:
            elsewhere = sorted(
                (m for m in by_key.get(key, []) if m.ep != ep and m.kind in ("spoken", "shot", "action")),
                key=lambda m: (abs(m.ep - ep), m.ep, m.start),
            )[:IDENTITY_MENTIONS]
            for m in elsewhere:
                who = f" {m.speaker}" if m.kind == "spoken" and m.speaker else f" {m.kind}"
                snippet = _window(texts.get(m.beat_id, ""), m.char_start, len(m.surface))
                lines.append(f"  Elsewhere, {index.display.get(key, key)}: E{m.ep:02d}{who}: {snippet}")
    return "\n".join(lines), asked


def _check_identity(label: str, allowed: list[str], episodes: list[int]):
    def check(out: IdentityOut) -> list[str]:
        problems = []
        for item in out.episodes:
            try:
                ep = int(str(item.episode).strip().lstrip("Ee"))
            except ValueError:
                problems.append(f'"{item.episode}" is not an episode number')
                continue
            if ep not in episodes:
                problems.append(f"episode {ep} is not one of {episodes}")
            value = (item.label or "").strip()
            if value.upper() == NONE:
                continue
            if value.casefold() == label.casefold():
                problems.append(f'"{value}" is the role label itself; use NONE for a person of its own')
            elif _match(value, allowed) is None:
                problems.append(f'"{value}" is not one of the other labels (or NONE)')
        return problems

    return check


def judge_identity(
    stats: dict[str, SpeakerStat], show: Show, index: MentionIndex, spec: ModelSpec
) -> dict[str, list[dict]]:
    """Ask, for each role label, who it is in each episode. Returns label -> verdicts."""
    roles = role_labels(stats)
    allowed = sorted(stats)
    prompts = {label: identity_prompt(label, stats, show, index) for label in roles}

    def one(job: tuple[str, int]):
        label, attempt = job
        prompt, asked = prompts[label]
        if attempt > 1:
            prompt += f"\n\n(Independent check {attempt} of {IDENTITY_TRIES}.)"
        others = [l for l in allowed if l != label]
        try:
            out = ask("identity", prompt, IdentityOut, spec, _check_identity(label, others, asked))
        except llm.LLMFailed as exc:
            LOG.warning("identity %s try %d failed: %s", label, attempt, exc)
            if exc.kind in FATAL_KINDS:
                raise
            return None
        verdicts = {}
        for item in out.episodes:
            ep = int(str(item.episode).strip().lstrip("Ee"))
            value = (item.label or "").strip()
            verdicts[ep] = {
                "label": label,
                "episode": ep,
                "is": NONE if value.upper() == NONE else _match(value, others),
                "confidence": _norm(item.confidence, CONFIDENCE, "low"),
                "reason": (item.reason or "").strip(),
            }
        return verdicts

    jobs = [(label, attempt) for label in roles for attempt in range(1, IDENTITY_TRIES + 1)]
    answers = llm.run_many("identity", jobs, one, spec.workers())
    out = {}
    for label in roles:
        tries = [answers[(label, a)] for a in range(1, IDENTITY_TRIES + 1) if answers.get((label, a))]
        voted = identity_majority(label, tries, prompts[label][1])
        if voted:
            out[label] = voted
    return out


def identity_majority(label: str, tries: list[dict[int, dict]], episodes: list[int]) -> list[dict]:
    """One verdict per episode that a majority of all tries agree on (R3, like the name judge).

    The answer is the one most tries gave; it counts only when more than half of IDENTITY_TRIES
    gave it. Its confidence is the lowest among those tries. A split is reported as unknown.
    """
    need = IDENTITY_TRIES // 2 + 1
    verdicts = []
    for ep in episodes:
        answers = [t[ep] for t in tries if ep in t and t[ep]["is"] is not None]
        if not answers:
            continue
        top, count = Counter(a["is"] for a in answers).most_common(1)[0]
        agreeing = [a for a in answers if a["is"] == top]
        if count < need:
            verdicts.append(
                {
                    "label": label,
                    "episode": ep,
                    "is": None,
                    "confidence": "low",
                    "reason": "tries disagree: " + ", ".join(sorted({str(a["is"]) for a in answers})),
                    "votes": f"{count} of {IDENTITY_TRIES}",
                }
            )
            continue
        verdicts.append(
            {
                "label": label,
                "episode": ep,
                "is": top,
                "confidence": min((a["confidence"] for a in agreeing), key=RANK.get),
                "reason": agreeing[0]["reason"],
                "votes": f"{count} of {IDENTITY_TRIES}",
            }
        )
    return verdicts


def identity_findings(
    verdicts: dict[str, list[dict]],
    stats: dict[str, SpeakerStat],
    show: Show,
    groups: list[SpeakerGroup],
) -> tuple[list[Finding], set[tuple[str, str]], list[str]]:
    """Turn verdicts into checks. Returns (findings, (beat id, group id) rows to drop, log).

    - A role label that is a named character in one episode: relabel its lines there (check).
    - A role label that is two people across episodes: one "two people" check.
    - When that contradicts a whole-show speaker group (the label is someone else in one
      episode), that episode's relabel rows from the group are dropped: approving them would
      give one person another's voice.
    Only medium and high answers count; low answers are logged and left alone.
    """
    group_of = {label: group for group in groups for label in group.labels}
    scenes_of = {label: set(stat.scenes) for label, stat in stats.items()}
    lines_of: dict[tuple[str, int], list] = defaultdict(list)
    for episode in show.episodes:
        for beat in episode.beats:
            if beat.kind == "line" and beat.speaker:
                lines_of[(beat.speaker, beat.ep)].append(beat)
    people = personal_names(sorted(stats))

    def named(label: str) -> bool:
        return bool(set(stats[label].core) & people) if label in stats else False

    def canonical(label: str) -> str:
        group = group_of.get(label)
        return group.canonical if group is not None and not group.intentional else label

    def co_speak(label: str, other: str, ep: int) -> bool:
        family = (set(group_of[other].labels) if other in group_of else {other}) - {label}
        mine ={s for s in scenes_of.get(label, set()) if s.startswith(f"E{ep:02d}S")}
        return any(mine & scenes_of.get(f, set()) for f in family)

    findings: list[Finding] = []
    drop: set[tuple[str, str]] = set()
    log: list[str] = []
    for label in sorted(verdicts):
        own_group = group_of.get(label)
        who_by_ep: dict[int, str] = {}
        for verdict in sorted(verdicts[label], key=lambda v: v["episode"]):
            ep, target, confidence = verdict["episode"], verdict["is"], verdict["confidence"]
            if (
                confidence == "low"
                and target not in (None, NONE)
                and own_group is not None
                and not own_group.intentional
                and target not in own_group.labels
                and not co_speak(label, target, ep)
            ):
                # Even an unsure answer that names someone else is reason not to rename this
                # episode's lines with the whole-show group: a person decides (failure 1).
                who_by_ep[ep] = f"{canonical(target)} (unsure)"
                for beat in lines_of[(label, ep)]:
                    drop.add((beat.id, own_group.id))
                log.append(f"{label} E{ep}: {target} (low), taken out of {own_group.id} for a person to decide")
                continue
            if (
                confidence == "low"
                and target not in (None, NONE)
                and not (own_group is not None and target in own_group.labels)
                and not co_speak(label, target, ep)
            ):
                # Unsure, like an unsure speaker merge (R5): shown to a person, never applied.
                who_by_ep[ep] = f"{canonical(target)} (unsure)"
                findings.append(_who_row(label, canonical(target), ep, lines_of[(label, ep)][0], verdict, edit=False))
                continue
            if confidence not in ("high", "medium") or target is None:
                log.append(f"{label} E{ep}: {target} ({confidence}), not used")
                continue
            if target == NONE:
                who_by_ep[ep] = ANOTHER
                continue
            if co_speak(label, target, ep):
                log.append(f"{label} E{ep}: {target} vetoed, they speak in one scene")
                who_by_ep[ep] = ANOTHER
                continue
            person = canonical(target)
            who_by_ep[ep] = person
            if own_group is not None and target in own_group.labels:
                continue                                  # the speaker judge already agrees
            if own_group is not None and own_group.intentional:
                # A disguise: the label stays; casting only needs to know it is the same voice.
                findings.append(_who_row(label, person, ep, lines_of[(label, ep)][0], verdict, edit=False))
                continue
            if named(label) or (not named(target) and stats[target].lines < stats[label].lines):
                # Two role labels: the smaller one is renamed by its own verdicts, not this one.
                # Note the link only when the other label's verdicts do not already make it.
                if not any(v["is"] == label for v in verdicts.get(target, [])):
                    findings.append(_who_row(label, person, ep, lines_of[(label, ep)][0], verdict, edit=False))
                continue
            for beat in sorted(lines_of[(label, ep)], key=lambda b: (b.scene, b.start)):
                findings.append(_who_row(label, person, ep, beat, verdict, edit=True))
                if own_group is not None:
                    drop.add((beat.id, own_group.id))
        people_here = {who.removesuffix(" (unsure)") for who in who_by_ep.values()}
        if own_group is not None and own_group.intentional:
            people_here = set()                           # one person in disguise, by design
        if len(people_here) >= 2:
            first_ep = min(who_by_ep)
            parts = []
            base = {e: x.removesuffix(" (unsure)") for e, x in who_by_ep.items()}
            for who in sorted(people_here, key=lambda w: min(e for e, x in base.items() if x == w)):
                eps = sorted(e for e, x in base.items() if x == who)
                unsure = all(who_by_ep[e].endswith(" (unsure)") for e in eps)
                parts.append(f"{who}{' (unsure)' if unsure else ''} in {_ranges(eps)}")
            findings.append(
                Finding(
                    detector="speakers",
                    severity="voice",
                    source="check",
                    confidence="medium",
                    ep=first_ep,
                    scene=0,
                    start="00:00.00",
                    where=label,
                    found=f"{label} may be two people: {'; '.join(parts)}",
                    suggestion=f"If so, give each person in {label} their own label and voice.",
                    context=_short(" / ".join(v["reason"] for v in verdicts[label] if v["reason"]), 70),
                    group=f"two:{label}",
                )
            )
    return findings, drop, log


def _who_row(label: str, person: str, ep: int, beat, verdict: dict, edit: bool) -> Finding:
    return Finding(
        detector="speakers",
        severity="voice",
        source="check",
        confidence=verdict["confidence"],
        ep=ep,
        scene=beat.scene,
        start=format_timestamp(beat.start),
        where=beat.id,
        found=label,
        suggestion=person,
        context=_short(verdict["reason"], 70),
        group=f"who:{label}>{person}",
        edit=Edit(at=f"{beat.id}.label", old=label, new=person) if edit else None,
    )


# ---- D4: spelling ----

def spelling_prompt(findings: list[Finding], show: Show) -> tuple[str, list[str]]:
    beats = {b.id: b for e in show.episodes for b in e.beats}
    loglines = {e.num: e.logline for e in show.episodes}
    order = {b.id: i for i, b in enumerate(b for e in show.episodes for b in e.beats)}
    flat = [b for e in show.episodes for b in e.beats]
    words: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        words[f.found].append(f)
    lines = [prompt_text("spelling"), "", "Words:"]
    for word in sorted(words):
        lines.append(f'Word "{word}"')
        for f in words[word][:2]:
            beat = beats[f.where]
            previous = next(
                (flat[i] for i in range(order[beat.id] - 1, -1, -1) if flat[i].kind == "line"),
                None,
            )
            lines.append(f"  Line ({beat.speaker}, E{beat.ep:02d}): {beat.text}")
            if previous is not None and previous.ep == beat.ep:
                lines.append(f"  Line before ({previous.speaker}): {previous.text}")
            summary = loglines.get(beat.ep, "")
            if summary:
                lines.append(f"  Episode summary: {summary[:240]}")
    return "\n".join(lines), sorted(words)


def _check_spelling(words: list[str]):
    def check(out: SpellingOut) -> list[str]:
        problems, seen = [], Counter()
        for item in out.words:
            match = _match(item.word, words)
            if match is None:
                problems.append(f'"{item.word}" is not one of the words given')
                continue
            seen[match] += 1
            verdict = item.verdict.strip().lower()
            if verdict not in ("typo", "valid"):
                problems.append(f'"{item.word}": verdict must be typo or valid, not "{item.verdict}"')
            if verdict == "typo" and (
                not item.correction.strip() or item.correction.strip().lower() == match.lower()
            ):
                problems.append(f'"{item.word}" is a typo but has no different correction')
        for word in words:
            if seen[word] != 1:
                problems.append(f'"{word}" must be judged exactly once (got {seen[word]})')
        return problems

    return check


def judge_spelling(
    findings: list[Finding], show: Show, spec: ModelSpec
) -> tuple[list[Finding], list[dict]]:
    """Return the findings kept as typos (source ai) and every verdict."""
    if not findings:
        return [], []
    prompt, words = spelling_prompt(findings, show)
    out = llm.run_one("spelling", lambda: ask("spelling", prompt, SpellingOut, spec, _check_spelling(words)))
    for item in out.words:
        item.word = _match(item.word, words)
        item.verdict = item.verdict.strip().lower()
    verdicts = {item.word: item for item in out.words}
    kept = []
    for f in findings:
        verdict = verdicts[f.found]
        if verdict.verdict == "typo":
            correction = verdict.correction.strip()
            kept.append(
                f.model_copy(
                    update={
                        "source": "ai",
                        "confidence": "high",
                        "suggestion": correction,
                        "edit": f.edit.model_copy(update={"new": correction}) if f.edit else None,
                    }
                )
            )
    return kept, [
        {"word": w, "verdict": verdicts[w].verdict, "correction": verdicts[w].correction.strip(), "reason": verdicts[w].reason.strip()}
        for w in words
    ]


# ---- comparing two runs (model choice) ----

def agreement(run_a: str, run_b: str) -> dict:
    """Share of D1 candidates split identically, D2 groups identical, D4 verdicts identical."""
    import json

    def load(run):
        folder = Path(run)
        groups = json.loads((folder / "groups.json").read_text(encoding="utf-8"))
        candidates = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
        return groups, candidates

    (ga, ca), (gb, _) = load(run_a), load(run_b)

    def partitions(groups, candidates):
        out = {}
        for cand in candidates:
            together = [frozenset(g["spellings"]) for g in groups["names"] if g["candidate"] == cand["id"]]
            covered = {s for part in together for s in part}
            singles = [frozenset([s]) for s in cand["spellings"] if s not in covered]
            out[cand["id"]] = frozenset(together + singles)
        return out

    pa, pb = partitions(ga, ca), partitions(gb, ca)
    name_diffs = [
        f"{cid}: A {sorted(sorted(p) for p in pa[cid])} vs B {sorted(sorted(p) for p in pb.get(cid, []))}"
        for cid in sorted(pa)
        if pa[cid] != pb.get(cid)
    ]
    names = (1 - len(name_diffs) / len(pa) if pa else 1.0, len(pa), name_diffs)

    sa = {frozenset(g["labels"]) for g in ga["speakers"]}
    sb = {frozenset(g["labels"]) for g in gb["speakers"]}
    union = sa | sb
    speaker_diffs = [f"only {'A' if g in sa else 'B'}: {sorted(g)}" for g in sorted(union ^ (sa & sb), key=sorted)]
    speakers = (len(sa & sb) / len(union) if union else 1.0, len(union), speaker_diffs)

    va = {v["word"]: v["verdict"] for v in ga["spelling_verdicts"]}
    vb = {v["word"]: v["verdict"] for v in gb["spelling_verdicts"]}
    words = sorted(set(va) | set(vb))
    spell_diffs = [f"'{w}': A {va.get(w)} vs B {vb.get(w)}" for w in words if va.get(w) != vb.get(w)]
    spelling = (1 - len(spell_diffs) / len(words) if words else 1.0, len(words), spell_diffs)
    return {"names": names, "speakers": speakers, "spelling": spelling}
