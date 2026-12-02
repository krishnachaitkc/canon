"""Streamlit front end for Canon: pick a script, check it, decide, download the fixed copy.

`build_approvals`, `zip_patch`, `zip_fixed`, `save_uploads`, `model_kwargs`, `run_totals`
and `key_warning` are pure (or filesystem-only) so tests cover them without a browser.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Sequence

import streamlit as st

from canon import llm
from canon.config import parse_route
from canon.errors import ErrorInfo, describe
from canon.issues import (
    KIND_TITLES,
    LANE_TITLES,
    LANES,
    SEVERITY_WHERE,
    WHERE_LABELS,
    ai_changes,
    build_cards,
    by_hand_rows,
    change_rows,
    check_places,
    decided_count,
    download_summary,
    issue_rows,
    metrics,
    progress_text,
    ready_places,
    will_fix_count,
    safe_text,
    status,
)
from canon.patch import patch
from canon.parse import parse_show
from canon.pipeline import run

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / "samples" / "ravenscar"
RUN_LOCK = threading.Lock()
_RUN_SLOT = None  # a main-page placeholder for the run's progress, set by main()
PAGES = ["Home", "Review", "Download"]
METHODS = ["Code only", "Code + AI"]
METHOD_CAPTIONS = [
    "Instant · free · sends nothing",
    "Code finds, AI judges",
]
MODEL_CHOICES = ["Gemini", "My AI key"]
MODEL_ALIASES = {
    "No AI": "Code only",
    "Gemini": "Gemini free",
    "Other model": "Custom",
    "My AI key": "Custom",
}
HAND_OPTIONS = ["I'll fix it by hand", "Not a problem"]
HAND_VALUES = {"I'll fix it by hand": "by_hand", "Not a problem": "not_a_problem"}
KIND_BY_LABEL = {label: kind for kind, label in KIND_TITLES.items()}
PRIVACY_LINE = "Files go only to the AI you choose. Code only sends nothing."
HOME_LINE = (
    "Canon finds script mistakes that AI voice and video would turn into errors viewers "
    "hear and see. Run it before you generate."
)
STAGE_WORDS = {
    "names": "AI is checking names",
    "speakers": "AI is checking speaker labels",
    "spelling": "AI is checking spoken spelling",
}
SLOW_MODEL_NOTE = (
    "A reasoning model can take several minutes on a full show. Each finished call is cached, "
    "so a stopped run resumes where it left off."
)
KEY_HELP = {
    "No AI": "No key is used, and nothing leaves this machine.",
    "Gemini": (
        "Paste a Google AI Studio key (starts with AQ. or AIza), or leave it empty "
        "to use the server key."
    ),
    "DeepSeek": (
        "Paste a DeepSeek key (normally starts with sk-), or leave it empty to use the "
        "server key."
    ),
    "Other model": "Paste the key for your endpoint, if it needs one. Leave empty to use the server key.",
    "My AI key": (
        "Any key: Claude, OpenAI, DeepSeek, Gemini, OpenRouter, Groq and more. Canon recognises "
        "the company from the key and picks a model."
    ),
}
MODEL_CAPTIONS = [
    "Free · server key",
    "Paste any AI key · Canon connects it",
]
EXTRA_HELP = (
    "Only needed for a company's own AI server. Paste its web address (URL), or the whole "
    "code example they gave you (the short curl or Python code that shows how to call their "
    "AI). Canon reads the address, key and model name from it."
)
MODEL_NAME_HELP = (
    "Only if their server needs a model name Canon cannot find by itself, for example "
    "gpt-4o-mini. Leave empty and Canon picks one."
)
PROBE_HELP = (
    "When the key's shape is unknown, Canon asks the big providers one at a time to list "
    "their models (no script text is sent). Turn this off to never send the key to a "
    "provider it does not look like."
)
REASONING_CHOICES = ["auto", "off", "low", "medium", "high"]
REASONING_HELP = (
    "How hard the model thinks on the names and spelling checks. Auto keeps Canon's measured "
    "default. If the model does not accept a setting, Canon drops it and says so."
)
SCRIPT_CAPTIONS = ["The bundled sample show", "Your .zip or .txt files"]
FILES_HELP = [
    "One `.zip` of episodes, or one or more `.txt` files.",
    "One episode per file.",
]
WHAT_IT_FINDS = [
    {
        "Kind": "Name",
        "What goes wrong": "One name, two spellings",
        "Example": "Thorn → Thorne",
    },
    {
        "Kind": "Voice label",
        "What goes wrong": "One person, two speaker labels",
        "Example": "LORD EDMUND → EDMUND",
    },
    {
        "Kind": "Time of day",
        "What goes wrong": "Night turns to day in the same moment",
        "Example": "NIGHT → DAY",
    },
    {
        "Kind": "Place",
        "What goes wrong": "One building gets two names in the same moment",
        "Example": "cathedral or chapel?",
    },
    {
        "Kind": "Spoken typo",
        "What goes wrong": "A misspelled word is read aloud",
        "Example": "recieve → receive",
    },
    {
        "Kind": "Format",
        "What goes wrong": "One episode writes its labels differently",
        "Example": "SCENE HEADING → Scene heading",
    },
]
WHY_IT_MATTERS = [
    (
        "Heard",
        "The AI voice reads every word as written. If one line says Thorne and the next says "
        "Thorn, viewers hear two different surnames.",
    ),
    (
        "Voice",
        "Each speaker label gets its own voice. EDMUND and LORD EDMUND are one man, but he "
        "would sound like two different people.",
    ),
    (
        "Seen",
        "The video is drawn from the scene heading. If one moment says NIGHT and the next "
        "says DAY, the sky flips from dark to sunny.",
    ),
]
KIND_PLURAL = {
    "name": "Names",
    "voice": "Voice labels",
    "time": "Time of day",
    "place": "Places",
    "typo": "Spoken typos",
    "format": "Format",
}
WHERE_PLAIN = {"heard": "spoken", "voice": "speaker label", "seen": "on screen", "notes": "notes"}
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|~$:])")


# AI Studio now issues "AQ." keys; older keys start with "AIza". Both work.
GOOGLE_KEY_PREFIXES = ("AQ.", "AIza")


def key_warning(choice: str, key: str) -> str | None:
    """A hint when a pasted key does not look like the chosen provider's key. Never blocks."""
    value = (key or "").strip()
    choice = MODEL_ALIASES.get(choice, choice)
    if not value or choice == "Code only":
        return None
    if choice == "DeepSeek" and not value.startswith("sk-"):
        return (
            "This does not look like a DeepSeek key (they normally start with sk-). "
            "If it belongs to another provider, choose Other model and enter that provider's base URL."
        )
    if choice == "Gemini free" and not value.startswith(GOOGLE_KEY_PREFIXES):
        return (
            "This does not look like a Google AI Studio key (they start with AQ. or AIza). "
            "Check the key, or choose Other model for another provider."
        )
    return None


def _upload_error(exc: Exception) -> ErrorInfo:
    return ErrorInfo(
        "That upload cannot be used",
        str(exc),
        ("Upload either one .zip file or one or more .txt files.",),
    )


def _show_error(info: ErrorInfo) -> None:
    """One short card: what failed, what to do, and the raw reply only on request."""
    st.error(f"**{info.title}**\n\n{info.cause}")
    if info.hints:
        st.markdown("**What to do next**")
        for hint in info.hints:
            st.markdown(f"- {hint}")
    detail = (info.detail or "").strip()
    if detail and detail != (info.cause or "").strip():
        with st.expander("Technical details"):
            st.code(detail, language="text")


def _set_progress(callback) -> None:
    """Register the live progress callback, on any build of the package.

    Streamlit reruns app.py from disk but keeps imported modules in memory, so a deploy
    can pair this file with an older `canon.llm` for a while. Progress is cosmetic; the
    run itself must never fail because the function is missing.
    """
    setter = getattr(llm, "set_progress", None)
    if setter is not None:
        setter(callback)


def _fail(info: ErrorInfo) -> None:
    st.session_state["canon_run"] = None
    st.session_state["canon_error"] = info.as_dict()
    st.session_state["goto"] = "Home"
    st.rerun()


def _go(page: str) -> None:
    st.session_state["goto"] = page
    st.rerun()


def _bridge_secrets() -> None:
    """Community Cloud stores secrets in st.secrets; the pipeline reads environment variables."""
    try:
        secrets = st.secrets
    except Exception:
        return
    for name in (
        "GEMINI_API_KEY",
        "LLM_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        try:
            value = secrets[name]
        except Exception:
            continue
        if value and not os.environ.get(name):
            os.environ[name] = str(value)


_bridge_secrets()


def has_server_key() -> bool:
    """True when this app has a Gemini key stored (env or Streamlit secrets)."""
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY"))


def model_kwargs(
    choice: str, custom_route: str = "", base_url: str = "", reasoning: str = "auto"
) -> dict[str, Any]:
    """The run() arguments for a model choice."""
    kwargs = _model_kwargs(choice, custom_route, base_url)
    if reasoning and reasoning != "auto" and not kwargs.get("no_model"):
        kwargs["reasoning"] = reasoning
    return kwargs


def _model_kwargs(choice: str, custom_route: str = "", base_url: str = "") -> dict[str, Any]:
    choice = MODEL_ALIASES.get(choice, choice)
    if choice == "Code only":
        return {"no_model": True}
    if choice == "Recorded AI":
        # The sample show's AI answers, recorded from DeepSeek and replayed: instant, free, offline.
        return {"model": "fake/recorded"}
    if choice == "Gemini free":
        return {"model": "gemini/gemini-3.5-flash-lite"}
    if choice == "DeepSeek":
        return {"model": "deepseek/deepseek-flash"}
    if choice != "Custom":
        raise ValueError(f"Unknown model choice: {choice}")
    route = custom_route.strip()
    parse_route(route)
    return {"model": route, "base_url": base_url.strip() or None}


def _upload_name(file: Any) -> str:
    return Path(str(getattr(file, "name", ""))).name


def _upload_bytes(file: Any) -> bytes:
    value = file.getvalue() if hasattr(file, "getvalue") else file.read()
    return value.encode("utf-8") if isinstance(value, str) else value


def save_uploads(files: Sequence[Any], destination: str | Path) -> str:
    """Save uploaded scripts outside the repo. Returns a folder or one zip path."""
    if not files:
        raise ValueError("Upload one .zip or one or more .txt files.")
    names = [_upload_name(file) for file in files]
    if any(not name for name in names):
        raise ValueError("Every upload needs a file name.")
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    if any(name.lower().endswith(".zip") for name in names):
        if len(files) != 1 or not names[0].lower().endswith(".zip"):
            raise ValueError("Upload either one .zip or one or more .txt files, not both.")
        path = dest / "upload.zip"
        path.write_bytes(_upload_bytes(files[0]))
        return str(path)
    if not all(name.lower().endswith(".txt") for name in names):
        raise ValueError("Only .zip and .txt scripts are accepted.")
    used: set[str] = set()
    for file, name in zip(files, names):
        stem, suffix = Path(name).stem, Path(name).suffix
        candidate, counter = name, 2
        while candidate in used:
            candidate = f"{stem}-{counter}{suffix}"
            counter += 1
        used.add(candidate)
        (dest / candidate).write_bytes(_upload_bytes(file))
    return str(dest)


def friendly_model(route: str) -> str:
    """A model name a person reading the screen understands."""
    value = str(route or "")
    if value.startswith("deepseek/"):
        return "DeepSeek"
    if value.startswith("gemini/"):
        return "Gemini"
    if value.startswith("fake/"):
        return "recorded AI answers"
    # openai/<name> or anthropic/<name>: the model name alone reads best.
    return value.split("/", 1)[1] if "/" in value else value


def run_totals(manifest: dict) -> dict:
    """Model, call, token and cost totals from a run manifest."""
    llm = manifest.get("llm") or {}
    model = "code only" if manifest.get("no_model") or not manifest.get("model") else manifest["model"][0]
    return {
        "model": model,
        "calls": sum(int(stage.get("calls", 0)) for stage in llm.values()),
        "cached": sum(int(stage.get("cached", 0)) for stage in llm.values()),
        "tokens_in": sum(int(stage.get("input_tokens", 0)) for stage in llm.values()),
        "tokens_out": sum(int(stage.get("output_tokens", 0)) for stage in llm.values()),
        "cost_usd": manifest.get("cost_usd", 0.0),
    }


def build_approvals(
    findings: list[dict],
    checked: dict[str, bool],
    overrides: dict[str, str],
    defaults: dict[str, str],
) -> dict:
    """The approvals.json patch.py reads. Every finding is true or false."""
    approvals: dict[str, Any] = {
        finding["id"]: bool(checked.get(finding["id"], False)) for finding in findings
    }
    canonical = {
        group: value
        for group, value in sorted(overrides.items())
        if value != defaults.get(group)
    }
    if canonical:
        approvals["canonical"] = canonical
    return approvals


def approvals_json(approvals: dict) -> str:
    return json.dumps(approvals, ensure_ascii=False, indent=1)


def zip_patch(run_dir: str | Path) -> bytes:
    """In-memory zip of patched/, patch.diff and patch.json, as patch.py wrote them."""
    run = Path(run_dir)
    patched = run / "patched"
    if not patched.is_dir() or not (run / "patch.diff").is_file() or not (run / "patch.json").is_file():
        raise FileNotFoundError("the patch output is missing")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(patched.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(run).as_posix())
        archive.write(run / "patch.diff", "patch.diff")
        archive.write(run / "patch.json", "patch.json")
    return buffer.getvalue()


def _changes_csv(changes: Sequence[dict]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["episode", "time", "where", "was", "now", "issue"])
    for row in changes:
        ep = int(row.get("episode") or 0)
        writer.writerow(
            [
                f"E{ep:02d}" if ep else "whole show",
                row.get("time", ""),
                row.get("where", ""),
                row.get("was", ""),
                row.get("now", ""),
                row.get("issue", ""),
            ]
        )
    return buffer.getvalue()


def _by_hand_txt(rows: Sequence[dict]) -> str:
    lines = ["These places need a hand edit. The original files are not changed."]
    for row in rows:
        ep = int(row.get("episode") or 0)
        where = row.get("where", "")
        label = f"E{ep:02d}" if ep else "whole show"
        lines.append(f"{label} · {where} · {row.get('title', '')}")
    return "\n".join(lines) + "\n"


def zip_fixed(
    run_dir: str | Path,
    changes: Sequence[dict] | None = None,
    by_hand: Sequence[dict] | None = None,
) -> bytes:
    """The download: fixed_scripts/, CHANGES.csv, changes.diff and fix_by_hand.txt."""
    run = Path(run_dir)
    patched = run / "patched"
    if not patched.is_dir() or not (run / "patch.diff").is_file():
        raise FileNotFoundError("the fixed scripts are missing")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(patched.rglob("*")):
            if path.is_file():
                archive.write(path, f"fixed_scripts/{path.relative_to(patched).as_posix()}")
        archive.writestr("CHANGES.csv", _changes_csv(changes or []))
        archive.write(run / "patch.diff", "changes.diff")
        archive.writestr("fix_by_hand.txt", _by_hand_txt(by_hand or []))
    return buffer.getvalue()


def _decisions_now(state: dict) -> tuple[dict, list, list]:
    """(approvals, change rows, by-hand rows) for the decisions made so far in this run."""
    result = state["result"]
    run_id = state["run_id"]
    cards = build_cards(result)
    fix = _fix_map(run_id)
    choices = _choices(run_id, result)
    rows = change_rows(cards, fix, choices)
    hand_rows = by_hand_rows(cards, _hand_map(run_id))
    defaults = {
        group.id: group.canonical
        for group in list(result.get("name_groups") or []) + list(result.get("speaker_groups") or [])
    }
    checked = {finding.id: bool(fix.get(finding.id)) for finding in result["findings"]}
    approvals = build_approvals(
        [finding.model_dump() for finding in result["findings"]], checked, choices, defaults
    )
    return approvals, rows, hand_rows


def _pack_fixed(state: dict) -> dict:
    """Write the fixed scripts for the current decisions and keep the zip for download."""
    run_dir = Path(state["run_dir"])
    approvals, rows, hand_rows = _decisions_now(state)
    approvals_path = run_dir / "approvals.json"
    approvals_path.write_text(approvals_json(approvals), encoding="utf-8")
    stats = patch(str(run_dir), str(approvals_path))
    packed = {
        "zip": zip_fixed(run_dir, rows, hand_rows),
        "stats": stats,
        "digest": _decisions_digest(approvals, rows, hand_rows),
    }
    st.session_state[f"fixed|{state['run_id']}"] = packed
    return packed


def _decisions_digest(approvals: dict, changes: Sequence[dict], by_hand: Sequence[dict]) -> str:
    payload = json.dumps(
        {"approvals": approvals, "changes": list(changes), "by_hand": list(by_hand)},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sample_zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(SAMPLE.glob("*.txt")):
            archive.write(path, path.name)
    return buffer.getvalue()


def _fix_key(run_id: str, finding_id: str) -> str:
    return f"fix|{run_id}|{finding_id}"


def _hand_key(run_id: str, card_id: str) -> str:
    return f"hand|{run_id}|{card_id}"


def _spell_key(run_id: str, group_id: str) -> str:
    return f"spelling|{run_id}|{group_id}"


def _fix_widget(run_id: str, finding_id: str) -> str:
    return f"wfix|{run_id}|{finding_id}"


def _hand_widget(run_id: str, card_id: str) -> str:
    return f"whand|{run_id}|{card_id}"


def _spell_widget(run_id: str, group_id: str) -> str:
    return f"wspell|{run_id}|{group_id}"


def _sync_fix(run_id: str, finding_id: str) -> None:
    st.session_state[_fix_key(run_id, finding_id)] = bool(
        st.session_state.get(_fix_widget(run_id, finding_id))
    )


def _sync_choice(run_id: str, group_id: str) -> None:
    value = st.session_state.get(_spell_widget(run_id, group_id))
    if value:
        st.session_state[_spell_key(run_id, group_id)] = value


def _sync_hand(run_id: str, card_id: str) -> None:
    value = st.session_state.get(_hand_widget(run_id, card_id))
    if value in HAND_OPTIONS:
        st.session_state[_hand_key(run_id, card_id)] = value


def _sync_fixes(run_id: str, widget_id: str, finding_ids: Sequence[str]) -> None:
    """One tick box can stand for several places that make the same change."""
    value = bool(st.session_state.get(_fix_widget(run_id, widget_id)))
    for finding_id in finding_ids:
        st.session_state[_fix_key(run_id, finding_id)] = value


def change_groups(card) -> list[list]:
    """The card's fixable places, one group per distinct change (same location and words)."""
    groups: dict[tuple, list] = {}
    for finding in card.findings:
        if finding.id not in card.fixable:
            continue
        edit = finding.edit
        groups.setdefault((edit.at, edit.nth, edit.old, edit.new), []).append(finding)
    return list(groups.values())


def change_label(group: list) -> str:
    """One line for one change. Several cuts that need the same fix are named once."""
    line = _place_line(group[0])
    if len(group) > 1:
        line = re.sub(r" \(cut [^)]*\)", "", line, count=1)
        line += f" · same fix for {len(group)} cuts"
    return line


def _set_fixes(run_id: str, finding_ids: Sequence[str], value: bool) -> None:
    for finding_id in finding_ids:
        st.session_state[_fix_key(run_id, finding_id)] = bool(value)
        st.session_state[_fix_widget(run_id, finding_id)] = bool(value)


def _prefixed(prefix: str) -> dict[str, Any]:
    return {
        str(key)[len(prefix):]: st.session_state[key]
        for key in list(st.session_state)
        if str(key).startswith(prefix)
    }


def _fix_map(run_id: str) -> dict[str, bool]:
    return {key: bool(value) for key, value in _prefixed(f"fix|{run_id}|").items()}


def _hand_map(run_id: str) -> dict[str, str]:
    return {
        key: HAND_VALUES[value]
        for key, value in _prefixed(f"hand|{run_id}|").items()
        if value in HAND_VALUES
    }


def _choices(run_id: str, result: dict) -> dict[str, str]:
    choices = {}
    for group in list(result.get("name_groups") or []) + list(result.get("speaker_groups") or []):
        choices[group.id] = st.session_state.get(_spell_key(run_id, group.id), group.canonical)
    return choices


def _clear_decisions(run_id: str) -> None:
    st.session_state.pop(f"finished|{run_id}", None)
    st.session_state.pop(f"fixed|{run_id}", None)
    for key in [str(key) for key in list(st.session_state)]:
        if f"|{run_id}|" in key and key.split("|", 1)[0] in (
            "fix",
            "hand",
            "spelling",
            "wfix",
            "whand",
            "wspell",
            "fixall",
            "details",
            "dialog",
        ):
            del st.session_state[key]


def _cut(text: str, limit: int = 70) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _md(text: str) -> str:
    """Script text shown as markdown, with every markdown character taken literally."""
    return _MD_SPECIAL.sub(r"\\\1", re.sub(r"\s+", " ", str(text or "")))


def _before_after(context: str, old: str, new: str, limit: int = 90) -> str:
    """The script line around the change, the old words struck through, the new ones in bold.

    '…the ~~Noble~~ **Nobleman** Matriarch…' reads in one glance.
    """
    text = " ".join(str(context or "").split())
    # Snippets can arrive already cut mid-word ('…he frozen'); drop the broken word.
    text, cut_left = re.subn(r"^(?:…|\.\.\.)\S*\s+", "", text)
    text, cut_right = re.subn(r"\s+\S*(?:…|\.\.\.)$", "", text)
    if not old or old == new:
        return _md(_cut(text, limit))
    match = re.search(r"(?<![A-Za-z0-9])" + re.escape(old) + r"(?![A-Za-z0-9])", text)
    if match is None:
        return f"{_md(_cut(text, limit))} · ~~{_md(old)}~~ → **{_md(new)}**"
    room = max(20, (limit - len(old)) // 2)
    start, end = max(0, match.start() - room), min(len(text), match.end() + room)
    # Cut at a space, never through a word.
    if start > 0:
        space = text.find(" ", start, match.start())
        start = space + 1 if space != -1 else match.start()
    if end < len(text):
        space = text.rfind(" ", match.end(), end)
        end = space if space != -1 else match.end()
    left = ("…" if start > 0 or cut_left else "") + _md(text[start : match.start()])
    right = _md(text[match.end() : end]) + ("…" if end < len(text) or cut_right else "")
    return f"{left}~~{_md(old)}~~ **{_md(new)}**{right}"


def _clock(start: str) -> str:
    """'00:22.80' -> '0:22'."""
    try:
        minutes, seconds = str(start).split(":", 1)
        return f"{int(minutes)}:{int(float(seconds)):02d}"
    except (ValueError, TypeError):
        return str(start or "")


JOIN_WHERE = re.compile(r"^E(\d+) S(\d+)\s*->\s*E(\d+) S(\d+)$")
# A scene-heading fix: the time of day (".time") or a building word in the heading (".heading").
TIME_AT = re.compile(r"^E(\d+)\.S(\d+)\.(?:time|heading)$")


def _changed_heading(finding) -> tuple[str, str, str] | None:
    """For a heading fix: ('Ep 11 scene 1', that scene's full heading, 'cut Ep 10 → Ep 11')."""
    edit, where = finding.edit, JOIN_WHERE.match(str(finding.where or ""))
    target = TIME_AT.match(edit.at) if edit is not None else None
    parts = str(finding.context or "").split(" | ")
    if not (where and target and len(parts) == 2):
        return None
    ep, num = int(target.group(1)), int(target.group(2))
    later = (ep, num) == (int(where.group(3)), int(where.group(4)))
    cut = f"cut Ep {int(where.group(1))} → Ep {int(where.group(3))}"
    return f"Ep {ep} scene {num}", parts[1] if later else parts[0], cut


def _place_line(finding) -> str:
    """One place in plain words: episode, time, where it shows up, then the change."""
    where = WHERE_PLAIN[SEVERITY_WHERE.get(finding.severity, "notes")]
    head = f"**Ep {finding.ep} · {_clock(finding.start)}** · {where}"
    edit = finding.edit
    changed = _changed_heading(finding) if finding.detector == "joins" else None
    if changed is not None:
        scene, heading, cut = changed
        old, new = edit.old, edit.new
        if edit.at.endswith(".heading"):
            # The heading writes the building in capitals ("INT. CHAPEL"); show it as written.
            from canon.edits import match_case

            spot = re.search(r"(?<![A-Za-z])" + re.escape(old) + r"(?![A-Za-z])", heading, re.IGNORECASE)
            if spot:
                old, new = spot.group(0), match_case(spot.group(0), new)
        return f"**{scene}** heading ({cut}) — {_before_after(heading, old, new, limit=160)}"
    if finding.detector == "speakers" and edit is not None:
        line = _cut(str(finding.context or "").strip().strip('"“”').strip(), 70)
        body = f"~~{_md(edit.old)}~~ **{_md(edit.new)}**: “{_md(line)}”"
    elif edit is not None:
        body = _before_after(finding.context, edit.old, edit.new)
    elif finding.suggestion and len(finding.found or "") <= 40:
        body = f"{_md(_cut(finding.context, 70))} · ~~{_md(finding.found)}~~ → **{_md(finding.suggestion)}**"
    else:
        body = _md(_cut(finding.context, 90))
    return f"{head} — {body}" if body else head


def _episodes_text(episodes: tuple[int, ...]) -> str:
    shown = [f"E{ep}" for ep in episodes[:4]]
    if len(episodes) > 4:
        shown.append(f"+{len(episodes) - 4}")
    return ", ".join(shown)


def _episode_ranges(episodes: tuple[int, ...]) -> str:
    """'E1–3, E21–24' for the download summary."""
    numbers = sorted({int(ep) for ep in episodes if ep})
    if not numbers:
        return ""
    parts = []
    start = previous = numbers[0]
    for number in numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        parts.append(f"E{start}" if start == previous else f"E{start}–{previous}")
        start = previous = number
    parts.append(f"E{start}" if start == previous else f"E{start}–{previous}")
    return ", ".join(parts)


def _start_run(
    input_mode: str,
    uploads,
    model_choice: str,
    custom_route: str,
    custom_base: str,
    api_key: str,
    reasoning: str = "auto",
    checker: str | None = None,
    notice: str = "",
    fresh: bool = False,
) -> bool:
    api_key = (api_key or "").strip()
    try:
        kwargs = model_kwargs(model_choice, custom_route, custom_base, reasoning)
    except ValueError as exc:
        _fail(describe(exc))
        return False

    label = "Sample show"
    if input_mode == "Sample show":
        input_path = str(SAMPLE)
    else:
        if not uploads:
            _fail(
                ErrorInfo(
                    "No scripts were uploaded",
                    "Upload one .zip file or one or more .txt files in the sidebar.",
                    ("Only .zip and .txt scripts are accepted.",),
                )
            )
            return False
        folder = tempfile.mkdtemp(prefix="canon_input_")
        try:
            input_path = save_uploads(uploads, folder)
        except Exception as exc:
            shutil.rmtree(folder, ignore_errors=True)
            _fail(_upload_error(exc))
            return False
        label = _upload_name(uploads[0])

    out_dir = tempfile.mkdtemp(prefix="canon_run_")
    key_env = st.session_state.get("canon_key_env")
    if not key_env:
        key_env = f"CANON_APP_KEY_{uuid.uuid4().hex}"
        st.session_state["canon_key_env"] = key_env
    api_key_env = key_env if model_choice != "No AI" and api_key else None
    if api_key_env:
        os.environ[api_key_env] = api_key

    previous = st.session_state.get("canon_run")
    if previous:
        _clear_decisions(previous["run_id"])
        st.session_state.pop(f"fixed|{previous['run_id']}", None)
    problem = None
    started = time.time()
    try:
        if model_choice == "No AI":
            status_label = "Checking the script (code only)..."
        else:
            status_label = f"Checking the script with {checker or model_choice}..."
        slot = _RUN_SLOT.container() if _RUN_SLOT is not None else st.container()
        with slot, st.status(status_label, expanded=True) as box:
            st.caption("Please don't click anything until it finishes: a click restarts the page and stops the check.")
            line = st.empty()
            bar = st.progress(0.0)

            last = {"key": None, "since": time.time()}

            def elapsed() -> str:
                seconds = int(time.time() - started)
                return f"{seconds // 60}m {seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"

            def progress(stage: str, done: int, total: int) -> None:
                # Called on every answer and every 2 seconds while waiting, so the clock moves.
                key = (stage, done, total)
                if key != last["key"]:
                    last["key"], last["since"] = key, time.time()
                quiet = time.time() - last["since"]
                if total:
                    bar.progress(min(1.0, done / total))
                    text = f"**{STAGE_WORDS.get(stage, stage)}** · {done} of {total} done · {elapsed()}"
                else:
                    text = f"**{stage}...** · {elapsed()}"
                if total and done < total and quiet >= 30:
                    text += (
                        "  \nStill working: the AI is thinking on a hard question. "
                        "This can take up to 3 minutes."
                    )
                line.markdown(text)

            _set_progress(progress)
            if RUN_LOCK.locked():
                line.markdown(
                    "**Waiting:** another check is running on this app (maybe in another tab). "
                    "Yours starts as soon as it ends."
                )
            try:
                with RUN_LOCK:
                    llm.READ_CACHE = not fresh
                    try:
                        result = run(input_path, out_dir, api_key_env=api_key_env, **kwargs)
                    finally:
                        llm.READ_CACHE = True
            finally:
                _set_progress(None)
            box.update(
                label=f"Done in {int(time.time() - started)}s", state="complete", expanded=False
            )
    except Exception as exc:
        problem = describe(exc)
    finally:
        if api_key_env:
            os.environ.pop(api_key_env, None)

    if problem is None and not result["manifest"].get("complete"):
        manifest = result["manifest"]
        problem = ErrorInfo(
            manifest.get("error_title") or "The run did not finish",
            manifest.get("error") or "The run stopped before it finished.",
            tuple(
                manifest.get("error_hints")
                or ("Run Canon again. Finished model calls are cached, so a retry skips them.",)
            ),
            manifest.get("error_detail") or "",
        )

    ai_warning = notice
    if problem is not None and model_choice != "No AI":
        # Never end a check on an error because the AI failed: fall back to Code only, which
        # needs no network, and say what happened. Finished AI answers stay cached.
        fallback_dir = tempfile.mkdtemp(prefix="canon_run_")
        try:
            with RUN_LOCK:
                fallback = run(input_path, fallback_dir, no_model=True)
        except Exception:
            fallback = None
        if fallback is not None and fallback["manifest"].get("complete"):
            result, out_dir = fallback, fallback_dir
            next_step = (
                "Fix the key, then press Check script again."
                if "key" in problem.title.lower()
                else "Finished AI answers are saved, so pressing Check script again resumes "
                "the AI where it stopped."
            )
            ai_warning = (
                f"The AI stopped ({problem.title.rstrip('.')}: {problem.cause.rstrip('.')}). "
                f"These are the Code only results. {next_step}"
            )
            checker = "Code only (AI stopped)"
            problem = None
    if problem is not None:
        _fail(problem)
        return False

    input_stats, input_warning = "", ""
    try:
        show = parse_show(input_path)
        scenes = sum(len(episode.scenes) for episode in show.episodes)
        spoken = sum(
            1 for episode in show.episodes for beat in episode.beats if beat.kind == "line"
        )
        input_stats = (
            f"Read {len(show.episodes)} episodes · {spoken:,} spoken lines · {scenes} scenes."
        )
        if show.unconsumed_lines:
            input_stats += f" {show.unconsumed_lines} lines were not understood."
        if not scenes or not spoken:
            input_warning = (
                "Canon found no scenes or spoken lines in these files, so there was little to "
                "check. Are they episode scripts in the same format as the sample show?"
            )
    except Exception:
        input_stats = f"Read {int(result['manifest'].get('counts', {}).get('episodes', 0))} episodes."

    st.session_state["canon_error"] = None
    st.session_state["canon_run"] = {
        "result": result,
        "manifest": result["manifest"],
        "run_dir": out_dir,
        "input_path": input_path,
        "run_id": uuid.uuid4().hex,
        "label": label,
        "checker": checker or model_choice,
        "input_stats": input_stats,
        "ai_warning": ai_warning,
        "input_warning": input_warning,
    }
    _go("Review")
    return True


def _conn_fingerprint(key: str, extra: str) -> str:
    return hashlib.sha256(f"{key.strip()}\n{extra.strip()}".encode()).hexdigest()


def _connection(key: str, extra: str) -> dict | None:
    """The saved connection, if it was made from this exact key and pasted text."""
    conn = st.session_state.get("canon_conn")
    if conn and conn.get("fingerprint") == _conn_fingerprint(key, extra):
        return conn
    return None


def _connect(key: str, extra: str, probe: bool, test: bool = True) -> dict | None:
    """Recognise the key, pick a model and (by default) make one tiny test call."""
    from canon.connect import connect

    previous = _connection(key, extra)
    st.session_state["canon_conn"] = None
    with st.spinner("Recognising the key..."):
        found = connect(f"{key.strip()}\n{extra.strip()}", probe=probe)
    if found.ok and previous and previous.get("model") and previous["model"] != found.model:
        found.model = previous["model"]
        if found.model not in found.models:
            found.models = [found.model, *found.models]
    conn = {
        "fingerprint": _conn_fingerprint(key, extra),
        "ok": found.ok,
        "message": found.message,
        "label": found.label,
        "kind": found.kind,
        "how": found.how,
        "tried": found.tried_line,
        "base_url": found.base_url,
        "model": found.model,
        "models": found.models,
        "key": found.key,
        "test": "",
    }
    if found.ok and test:
        from canon.__main__ import check_model

        env = st.session_state.get("canon_key_env") or f"CANON_APP_KEY_{uuid.uuid4().hex}"
        st.session_state["canon_key_env"] = env
        os.environ[env] = found.key
        try:
            with st.spinner(f"Asking {found.model} for one tiny answer..."):
                with RUN_LOCK:
                    ok, message = check_model(found.route, found.base_url, env)
        finally:
            os.environ.pop(env, None)
        conn["ok"] = ok
        conn["test"] = message
        if not ok:
            conn["message"] = (
                f"{found.label} accepted the key, but the test call to {found.model} failed. "
                "Pick another model below and press Connect again."
            )
    st.session_state["canon_conn"] = conn
    return conn


def _connect_error(conn: dict | None) -> ErrorInfo:
    """A failed connection as a full-page error, so old results are never mistaken for new ones."""
    if not conn:
        return ErrorInfo(
            "No API key",
            "Paste an API key first.",
            ("Paste the key in the sidebar under My AI key, then press Check script.",),
        )
    tried = f" Tried: {conn['tried']}." if conn.get("tried") else ""
    return ErrorInfo(
        "Canon could not connect to your AI",
        conn.get("message", "") + tried,
        (
            "Check the key was pasted whole, with no spaces.",
            "For a company gateway, paste its URL or code example under 'Given a URL or code example?'.",
            "Or choose Code only to check without a model.",
        ),
        conn.get("test", ""),
    )


def _connection_panel(key: str, extra: str) -> None:
    conn = _connection(key, extra)
    if not conn:
        if key.strip():
            st.caption("Press Connect to check the key, or just press Check script.")
        return
    if conn["ok"]:
        st.success(f"Connected: {conn['model']} via {conn['label']}")
        if conn.get("how"):
            st.caption(f"Recognised from {conn['how']}.")
    else:
        st.error(conn["message"])
        if conn.get("test"):
            st.code(conn["test"], language="text")
    if conn.get("tried") and (conn["tried"].count(",") >= 1 or not conn["ok"]):
        st.caption(f"Tried: {conn['tried']}")
    if conn.get("models"):
        current = conn["model"] if conn["model"] in conn["models"] else conn["models"][0]
        picked = st.selectbox(
            "Model",
            conn["models"],
            index=conn["models"].index(current),
            key=f"conn_model|{conn['fingerprint'][:12]}",
            accept_new_options=True,
            help="Canon picked this one. Choose or type another if you prefer.",
        )
        if picked and picked != conn["model"]:
            conn["model"] = picked


def _files_help() -> None:
    for line in FILES_HELP:
        st.markdown(f"- {line}")


def _sidebar() -> None:
    with st.sidebar:
        st.title("Canon")
        st.caption("Script continuity checker")

        st.markdown("**1 Script**")
        input_mode = st.radio(
            "Script",
            ["Sample show", "My files"],
            captions=SCRIPT_CAPTIONS,
            key="input_mode",
            label_visibility="collapsed",
        )
        uploads = []
        if input_mode == "My files":
            uploads = st.file_uploader(
                "Upload .zip or .txt", type=["zip", "txt"], accept_multiple_files=True, key="uploads"
            )
        with st.popover("What files work?"):
            _files_help()

        st.markdown("**2 How to check**")
        method = st.radio(
            "How to check",
            METHODS,
            captions=METHOD_CAPTIONS,
            key="method",
            label_visibility="collapsed",
        )
        model_choice = "No AI"
        if method != "Code only":
            st.markdown("**3 AI model**")
            captions = list(MODEL_CAPTIONS)
            if not has_server_key():
                captions[0] = "Needs a Gemini key (none stored on this app)"
            model_choice = st.radio(
                "AI model",
                MODEL_CHOICES,
                captions=captions,
                key="model_choice",
                label_visibility="collapsed",
            )
        custom_route, custom_base, api_key, reasoning = "", "", "", "auto"
        extra, probe = "", True
        if model_choice != "No AI":
            api_key = st.text_input(
                "API key",
                type="password",
                key="api_key",
                help=KEY_HELP[model_choice],
            )
            warning = key_warning(model_choice, api_key)
            if warning:
                st.warning(warning)
        if model_choice == "My AI key":
            with st.expander("Have a URL or code example?"):
                extra = st.text_area(
                    "URL or code example",
                    key="conn_extra",
                    height=90,
                    placeholder="https://ai.company.com/v1\nor paste their whole curl / Python code",
                    help=EXTRA_HELP,
                )
                model_name = st.text_input(
                    "Model name (optional)",
                    key="conn_model_name",
                    placeholder="e.g. gpt-4o-mini",
                    help=MODEL_NAME_HELP,
                )
                if model_name.strip():
                    # The connect step reads model="..." from the pasted text.
                    extra = f'{extra}\nmodel="{model_name.strip()}"'.strip()
            with st.expander("Options"):
                probe = st.toggle(
                    "Try other companies if the key is unknown", True, key="conn_probe", help=PROBE_HELP
                )
                reasoning = st.selectbox(
                    "Reasoning", REASONING_CHOICES, key="reasoning", help=REASONING_HELP
                )
            if st.button("Connect", key="connect_button", width="stretch"):
                if api_key.strip() or extra.strip():
                    _connect(api_key, extra, probe)
                else:
                    st.warning("Paste an API key first.")
            _connection_panel(api_key, extra)
        # Saved AI answers are always reused: a script checked before is fast and free.
        fresh = False
        if model_choice != "No AI":
            st.caption(SLOW_MODEL_NOTE)

        if st.button("Check script", key="run_button", type="primary", width="stretch"):
            checker = "Code only" if model_choice == "No AI" else model_choice
            notice = ""
            if model_choice == "Gemini" and not api_key.strip() and not has_server_key():
                # No key anywhere: say so plainly and still check the script with code.
                model_choice, checker = "No AI", "Code only (no Gemini key)"
                notice = (
                    "This app has no Gemini key stored, so these are the Code only results. "
                    "Paste a Gemini key in the API key box, or choose My AI key, then press "
                    "Check script again."
                )
            go = True
            if model_choice == "My AI key":
                # No Connect pressed (or it failed): connect now, with the tiny test call, so a
                # bad key stops here in a second instead of part-way through a long run.
                conn = _connection(api_key, extra)
                if not (conn and conn.get("ok")):
                    conn = _connect(api_key, extra, probe) if (api_key.strip() or extra.strip()) else None
                if conn and conn.get("ok") and conn.get("model") and conn.get("kind"):
                    custom_route = f"{conn['kind']}/{conn['model']}"
                    custom_base = conn.get("base_url") or ""
                    api_key = conn.get("key") or api_key
                    checker = f"{conn['model']} via {conn['label']}"
                elif conn:
                    # The key did not connect: still check the script with Code only and say
                    # why at the top, so the demo goes on. Fix the key, then check again.
                    info = _connect_error(conn)
                    model_choice, custom_route, custom_base, api_key = "No AI", "", "", ""
                    checker = "Code only (AI not connected)"
                    notice = (
                        f"Canon could not connect to your AI ({info.cause.rstrip('.')}). These "
                        "are the Code only results. Fix the key, then press Check script again."
                    )
                else:
                    go = False
                    _fail(_connect_error(conn))
            if go:
                _start_run(
                    input_mode, uploads, model_choice, custom_route, custom_base, api_key,
                    reasoning, checker=checker, notice=notice, fresh=fresh,
                )

        state = st.session_state.get("canon_run")
        if state and state.get("manifest", {}).get("complete"):
            cards = build_cards(state["result"])
            fix = _fix_map(state["run_id"])
            hand = _hand_map(state["run_id"])
            decided = decided_count(cards, fix, hand)
            st.divider()
            st.caption(
                f"✓ {state.get('label', 'Sample show')} · {state.get('checker', 'Code only')} · "
                f"{len(cards)} issues · {decided} decided"
            )
            if st.button("Clear", key="clear_run"):
                _clear_decisions(state["run_id"])
                st.session_state["canon_run"] = None
                st.session_state["canon_error"] = None
                _go("Home")
        st.caption(PRIVACY_LINE)


def _empty_state(page: str) -> None:
    st.subheader("Check a script first")
    st.write("Pick a script in the sidebar, then press Check script.")
    if st.button("Back to Home", key=f"empty|{page}"):
        _go("Home")


def _home() -> None:
    st.title("Canon")
    st.write(HOME_LINE)
    if st.button("Try the sample now", key="sample_now", type="primary"):
        _start_run("Sample show", [], "Recorded AI", "", "", "")
    st.caption(
        "Checks the 4-episode sample with AI answers recorded earlier: instant and free. "
        "To check your own script, use the sidebar."
    )

    st.divider()
    st.subheader("Why it matters")
    columns = st.columns(3)
    for column, (title, body) in zip(columns, WHY_IT_MATTERS):
        with column, st.container(border=True):
            st.subheader(title)
            st.write(body)

    st.subheader("How it works")
    steps = [
        ("1", "Pick a script", "The sample show, a .zip, or one or more .txt files."),
        ("2", "Check", "Code finds every case, AI judges, code double-checks."),
        ("3", "Decide", "One click per issue, or Fix all ready."),
        ("4", "Download", "Get the fixed copy. Your files are never changed."),
    ]
    columns = st.columns(4)
    for column, (number, title, body) in zip(columns, steps):
        with column, st.container(border=True):
            st.markdown(f"**{number}. {title}**")
            st.caption(body)

    st.subheader("What it finds")
    st.dataframe(WHAT_IT_FINDS, hide_index=True, width="stretch")

    st.subheader("What files work")
    _files_help()
    st.download_button(
        "Download the sample show (.zip)",
        _sample_zip(),
        file_name="ravenscar-sample.zip",
        mime="application/zip",
        key="dl_sample_zip",
    )

    st.divider()
    st.caption("It does not check grammar, plot facts, costumes or props.")


def _lane_header(lane: str, cards: list, run_id: str) -> None:
    note = " (double check)" if lane == "hand" else ""
    st.subheader(f"{LANE_TITLES[lane]}{note} ({len(cards)})")
    if lane == "check":
        places = check_places(cards)
        if st.button(
            f"Fix these too ({len(places)} {'place' if len(places) == 1 else 'places'})",
            key=f"fixcheck|{run_id}",
            disabled=not places,
        ):
            _set_fixes(run_id, [fid for card in cards for fid in card.fixable], True)
            st.rerun()


def _draw_card(card, run_id: str, fix: dict, hand: dict) -> None:
    with st.container(border=True):
        top = st.columns([3, 2])
        where = card.where_label.lower()
        top[0].caption(card.kind_label if where in card.kind_label.lower() else f"{card.kind_label} · {where}")
        chip = status(card, fix, hand)
        color = "gray"
        if chip.startswith("Fixing"):
            color = "green"
        elif chip in ("Keep as written", "Not a problem"):
            color = "blue"
        elif chip == "Will fix by hand":
            color = "orange"
        top[1].badge(chip, color=color)
        st.markdown(f"**{card.title}**")
        st.markdown(f"**Problem:** {card.problem}")
        st.markdown(f"**{_why_label(card)}:** {card.why}")
        count = f"{len(card.places)} place{'s' if len(card.places) != 1 else ''}"
        episodes = _episodes_text(card.episodes)
        st.caption(f"{count} · {episodes}" if episodes else count)
        example = next((item for item in card.findings if item.context), None)
        if example is not None and card.kind in ("time", "place"):
            st.caption("Headings: " + _md(_cut(example.context)))
        elif example is not None:
            st.caption("Example: " + _place_line(example))
        st.caption(card.how_found)
        buttons = st.columns(2)
        if card.fixable:
            all_on = all(fix.get(fid) for fid in card.fixable)
            changes = len(change_groups(card))
            label = "✓ Fixing · Undo" if all_on else ("Fix" if changes == 1 else f"Fix all {changes}")
            if buttons[0].button(label, key=f"fixall|{run_id}|{card.id}"):
                _set_fixes(run_id, card.fixable, not all_on)
                st.rerun()


def _why_label(card) -> str:
    return "What to do" if card.lane == "hand" else "Why this fix"


@functools.lru_cache(maxsize=4)
def scene_facts(input_path: str) -> dict:
    """Each scene's heading and its first and last picture, plus each episode's notes."""
    show = parse_show(input_path)
    scenes, notes = {}, {}

    def picture(beat) -> dict:
        kind = {"shot": "camera", "action": "action", "sfx": "sound", "line": beat.speaker or "line"}
        return {"at": _clock_seconds(beat.start), "who": kind.get(beat.kind, beat.kind), "text": beat.text}

    for episode in show.episodes:
        notes[str(episode.num)] = episode.continuity
        for scene in episode.scenes:
            beats = [b for b in episode.beats if b.scene == scene.num]
            visual = [b for b in beats if b.kind in ("shot", "action")] or beats
            scenes[f"{episode.num}:{scene.num}"] = {
                "heading": scene.heading,
                "first": picture(visual[0]) if visual else None,
                "last": picture(visual[-1]) if visual else None,
            }
    return {"scenes": scenes, "notes": notes}


def _clock_seconds(value: float) -> str:
    return f"{int(value) // 60}:{int(value) % 60:02d}"


HOW_TO_DECIDE = {
    "time": (
        "Read the two pictures. If the story goes straight on, the sky must match: press Fix. "
        "If time passes between them (a new place, a new day), it is not a mistake: leave it."
    ),
    "place": (
        "If it is one building, use the same name in both headings. "
        "If the characters really go into another building, choose 'Not a problem'."
    ),
}
# A place card that carries a fix: the person presses Fix instead of editing by hand.
PLACE_WITH_FIX = (
    "If it is one building, press Fix to use one name. "
    "If the characters really go into another building, it is not a mistake: leave it."
)


def how_to_decide(card) -> str:
    """The 'How to decide' advice for a time or place card, matching what the card offers."""
    if card.kind == "place" and card.fixable:
        return PLACE_WITH_FIX
    return HOW_TO_DECIDE.get(card.kind, "")


def cut_lines(card, facts: dict) -> list[str]:
    """Before/after the cut for a time or place card, as markdown lines. Pure."""
    match = next((JOIN_WHERE.match(str(f.where or "")) for f in card.findings if JOIN_WHERE.match(str(f.where or ""))), None)
    if match is None:
        return []
    ep_a, sc_a, ep_b, sc_b = (int(x) for x in match.groups())
    before, after = facts["scenes"].get(f"{ep_a}:{sc_a}"), facts["scenes"].get(f"{ep_b}:{sc_b}")
    if not before or not after:
        return []
    lines = [f"**Before the cut** · Ep {ep_a} scene {sc_a} · `{before['heading']}`"]
    if before["last"]:
        pic = before["last"]
        lines.append(f"Last picture ({pic['at']}, {_md(pic['who'])}): {_md(_cut(pic['text'], 220))}")
    lines.append(f"**After the cut** · Ep {ep_b} scene {sc_b} · `{after['heading']}`")
    if after["first"]:
        pic = after["first"]
        lines.append(f"First picture ({pic['at']}, {_md(pic['who'])}): {_md(_cut(pic['text'], 220))}")
    notes = facts["notes"].get(str(ep_b), "") if ep_b != ep_a else ""
    if notes:
        lines.append(f"**Episode {ep_b} notes:** {_md(_cut(notes, 260))}")
    return lines


def _cut_section(card, state: dict) -> None:
    if card.kind not in HOW_TO_DECIDE:
        return
    try:
        lines = cut_lines(card, scene_facts(state["input_path"]))
    except Exception:
        return
    if not lines:
        return
    st.markdown("  \n".join(lines))
    st.info(f"**How to decide:** {how_to_decide(card)}")


@st.dialog("Details", width="large")
def _details(card) -> None:
    state = st.session_state.get("canon_run")
    if not state:
        return
    run_id = state["run_id"]
    st.subheader(card.title)
    st.markdown(f"**Problem:** {card.problem}")
    st.markdown(f"**{_why_label(card)}:** {card.why}")
    _cut_section(card, state)

    if card.options and card.group_id and card.fixable:
        current = st.session_state.get(_spell_key(run_id, card.group_id), card.default)
        index = card.options.index(current) if current in card.options else 0
        label = "Correct spelling:" if card.kind == "name" else "Correct label:"
        chosen = st.selectbox(
            label,
            list(card.options),
            index=index,
            key=_spell_widget(run_id, card.group_id),
            on_change=_sync_choice,
            args=(run_id, card.group_id),
        )
        if chosen != card.default:
            st.info(
                f"Places already written '{card.default}' will also change to '{chosen}'."
            )

    fix = _fix_map(run_id)
    if card.fixable:
        changes = change_groups(card)
        ticked = sum(1 for group in changes if all(fix.get(f.id) for f in group))
        st.markdown(
            f"**What changes** · {len(changes)} change{'s' if len(changes) != 1 else ''} · "
            f"fixing {ticked}"
        )
        st.caption("Struck-through words are what the script says now; bold is the fix.")
        if len(changes) > 1:
            all_col, none_col = st.columns(2)
            all_col.button(
                f"Fix all {len(changes)}",
                key=f"dialog_all|{run_id}|{card.id}",
                on_click=_set_fixes,
                args=(run_id, card.fixable, True),
                width="stretch",
            )
            none_col.button(
                "Fix none",
                key=f"dialog_none|{run_id}|{card.id}",
                on_click=_set_fixes,
                args=(run_id, card.fixable, False),
                width="stretch",
            )
        for group in changes:
            first = group[0]
            ids = [f.id for f in group]
            st.checkbox(
                change_label(group),
                value=all(fix.get(fid) for fid in ids),
                key=_fix_widget(run_id, first.id),
                on_change=_sync_fixes,
                args=(run_id, first.id, ids),
            )

    if card.lane == "hand" and not card.fixable:
        st.markdown(f"**Where it happens** · {len(card.findings)} place{'s' if len(card.findings) != 1 else ''}")
        for finding in card.findings:
            if card.kind in ("time", "place"):
                st.markdown(
                    f"- **Ep {finding.ep} · {_clock(finding.start)}** — {_md(_cut(finding.context, 110))}"
                )
            elif card.kind == "voice":
                st.markdown(
                    f"- **Ep {finding.ep} · {_clock(finding.start)}** — first line under "
                    f"{_md(finding.where)}"
                )
            else:
                st.markdown(f"- {_place_line(finding)}")
        current = st.session_state.get(_hand_key(run_id, card.id))
        choice = st.radio(
            "What will you do?",
            HAND_OPTIONS,
            index=HAND_OPTIONS.index(current) if current in HAND_OPTIONS else None,
            key=_hand_widget(run_id, card.id),
            on_change=_sync_hand,
            args=(run_id, card.id),
        )
        if choice is None:
            st.caption("Pick one so Review can show this issue as decided.")

    sources = {finding.source for finding in card.findings}
    if card.reason and sources & {"ai", "check"}:
        st.markdown("**AI's reason**")
        st.write(card.reason)
    with st.expander("Technical details (IDs in the files)"):
        st.caption(f"Issue {card.group_id or card.id} · how found: {card.how_found}")
        for finding in card.findings:
            st.caption(f"{finding.id} · E{finding.ep:02d} · {finding.start} · {finding.where}")
    if st.button("Done", key=f"done|{run_id}|{card.id}", type="primary"):
        st.rerun()


def _visible_cards(cards: list, query: str, kinds: list[str], hide: bool, fix: dict, hand: dict) -> list:
    shown = []
    for card in cards:
        if kinds and card.kind not in kinds:
            continue
        if hide and (status(card, fix, hand) != "Not decided"):
            continue
        if query:
            haystack = " ".join(
                [card.title, card.sentence, card.kind_label, card.how_found]
                + [f"E{ep}" for ep in card.episodes]
            ).lower()
            if query.lower() not in haystack:
                continue
        shown.append(card)
    return shown


def _review(state: dict) -> None:
    result = state["result"]
    run_id = state["run_id"]
    cards = build_cards(result)
    fix = _fix_map(run_id)
    hand = _hand_map(run_id)
    counts = metrics(cards)

    columns = st.columns(5)
    for column, (label, value) in zip(
        columns,
        [
            ("Issues", counts["issues"]),
            ("Heard", counts["heard"]),
            ("Voice", counts["voice"]),
            ("Seen", counts["seen"]),
            ("Episodes", counts["episodes"]),
        ],
    ):
        column.metric(label, value)

    if state.get("ai_warning"):
        st.warning(state["ai_warning"])
    if state.get("input_warning"):
        st.warning(state["input_warning"])
    if state.get("input_stats"):
        st.caption(state["input_stats"])
    totals = run_totals(state["manifest"])
    if totals["model"] == "code only":
        st.caption("Checked with Code only: nothing was sent anywhere. Cost $0.")
    elif str(totals["model"]).startswith("fake/"):
        st.caption("Checked with AI answers recorded earlier for this sample. Cost $0.")
    else:
        cost = "unknown" if totals["cost_usd"] is None else f"${float(totals['cost_usd']):.4f}"
        st.caption(
            f"Checked with {friendly_model(totals['model'])} · {totals['calls']} AI calls "
            f"({totals['cached']} reused) · cost {cost}"
        )
    changed = ai_changes(result, cards)
    if changed:
        st.info("**What the AI changed:** " + " · ".join(changed) + ".")

    total = len(cards)
    finished = bool(st.session_state.get(f"finished|{run_id}"))
    decided = total if finished else decided_count(cards, fix, hand)
    st.progress(decided / total if total else 0.0, text=f"Decided {decided} of {total} issues")
    if finished:
        places = will_fix_count(cards, fix)
        st.caption(
            f"Ready to fix: all fixed · the other cards are left as they are · "
            f"{places} {'place' if places == 1 else 'places'} will be fixed"
        )
    else:
        st.caption(progress_text(cards, fix, hand))

    ready = ready_places(cards)
    ready_issues = sum(1 for card in cards if card.lane == "ready")
    check_issues = sum(1 for card in cards if card.lane == "check")
    actions = st.columns([2, 2, 1])
    if actions[0].button(
        f"✓ Fix all ready ({len(ready)} {'place' if len(ready) == 1 else 'places'})",
        key=f"fixready|{run_id}",
        type="primary",
        disabled=not ready,
    ):
        _set_fixes(run_id, ready, True)
        st.session_state[f"finished|{run_id}"] = True
        try:
            _pack_fixed(state)
        except Exception as exc:
            st.session_state[f"pack_error|{run_id}"] = safe_text(f"{type(exc).__name__}: {exc}")
        st.session_state[f"ready_note|{run_id}"] = (
            f"All {ready_issues} ready {'issue' if ready_issues == 1 else 'issues'} are set "
            f"to be fixed ({len(ready)} {'place' if len(ready) == 1 else 'places'}). "
            f"Next: look at Check first ({check_issues})."
        )
        st.rerun()
    note = st.session_state.pop(f"ready_note|{run_id}", None)
    if note:
        st.success(note)
    if not ready:
        actions[0].caption("Nothing here was checked by AI. Look at Check first, or check again with Gemini (free).")
    if finished:
        packed = st.session_state.get(f"fixed|{run_id}")
        if packed is not None:
            approvals, rows, hand_rows = _decisions_now(state)
            if packed["digest"] != _decisions_digest(approvals, rows, hand_rows):
                try:
                    packed = _pack_fixed(state)  # a card was changed since: rebuild the copy
                except Exception as exc:
                    packed = None
                    st.session_state[f"pack_error|{run_id}"] = safe_text(f"{type(exc).__name__}: {exc}")
        if packed is not None:
            actions[1].download_button(
                "⬇ Download fixed scripts",
                packed["zip"],
                file_name="fixed_scripts.zip",
                mime="application/zip",
                key=f"dl_review|{run_id}",
                type="primary",
            )
        error = st.session_state.pop(f"pack_error|{run_id}", None)
        if error:
            st.error(f"The fixed scripts could not be made: {error}")
    if actions[2].button("Clear all", key=f"clearall|{run_id}"):
        _clear_decisions(run_id)
        st.rerun()

    filters = st.columns([2, 3, 1])
    query = filters[0].text_input(
        "Search", placeholder="Name, label or episode, e.g. E22", key=f"search|{run_id}"
    )
    picked = filters[1].pills(
        "Kind",
        list(KIND_TITLES.values()),
        selection_mode="multi",
        key=f"kinds|{run_id}",
    )
    hide = filters[2].toggle("Hide decided", key=f"hide|{run_id}")
    kinds = [KIND_BY_LABEL[label] for label in (picked or [])]

    for lane in LANES:
        lane_cards = [card for card in cards if card.lane == lane]
        _lane_header(lane, lane_cards, run_id)
        shown = _visible_cards(lane_cards, query, kinds, hide, fix, hand)
        if not shown:
            st.caption("None here.")
            continue
        # Within a lane, one block per kind (names together, voices together, ...).
        for kind in KIND_TITLES:
            kind_cards = [card for card in shown if card.kind == kind]
            if not kind_cards:
                continue
            st.markdown(f"##### {KIND_PLURAL[kind]} ({len(kind_cards)})")
            columns = st.columns(3)
            for index, card in enumerate(kind_cards):
                with columns[index % 3]:
                    _draw_card(card, run_id, fix, hand)

    st.divider()
    if st.button("Next: download →", key=f"next|{run_id}", type="primary"):
        _go("Download")


def _download(state: dict) -> None:
    result = state["result"]
    run_id = state["run_id"]
    run_dir = Path(state["run_dir"])
    cards = build_cards(result)
    fix = _fix_map(run_id)
    hand = _hand_map(run_id)
    choices = _choices(run_id, result)
    rows = change_rows(cards, fix, choices)
    hand_rows = by_hand_rows(cards, hand)

    st.subheader("Download")
    if not rows:
        st.info("Nothing to fix yet. Tick fixes in Review.")
        if st.button("Back to Review", key=f"back|{run_id}"):
            _go("Review")
        return

    st.write(download_summary(cards, fix, hand))
    st.caption("A voice label change renames who speaks a line; the words stay the same.")
    issues = issue_rows(cards, fix, choices)
    summary = [
        {
            "Issue": item["issue"],
            "Kind": item["kind"],
            "Places": item["places"],
            "Episodes": _episode_ranges(item["episodes"]),
        }
        for item in issues
    ]
    st.dataframe(summary, hide_index=True, width="stretch")
    for item in issues:
        label = f"{item['issue']} · {item['places']} place{'s' if item['places'] != 1 else ''}"
        with st.expander(label):
            preview = [
                {
                    "Episode": f"E{row['episode']}" if row["episode"] else "Whole show",
                    "Time": row["time"],
                    "Heard/Seen/Voice/Notes": row["where_label"],
                    "Line": _cut(row.get("context", ""), 80),
                    "Was → Now": f"{row['was']} → {row['now']}",
                }
                for row in item["rows"]
            ]
            st.dataframe(preview, hide_index=True, width="stretch")

    defaults = {
        group.id: group.canonical
        for group in list(result.get("name_groups") or []) + list(result.get("speaker_groups") or [])
    }
    checked = {finding.id: bool(fix.get(finding.id)) for finding in result["findings"]}
    approvals = build_approvals(
        [finding.model_dump() for finding in result["findings"]], checked, choices, defaults
    )
    packed_key = f"fixed|{run_id}"
    if st.button("Make fixed scripts", key=f"make|{run_id}", type="primary"):
        approvals_path = run_dir / "approvals.json"
        approvals_path.write_text(approvals_json(approvals), encoding="utf-8")
        try:
            stats = patch(str(run_dir), str(approvals_path))
            data = zip_fixed(run_dir, rows, hand_rows)
        except Exception as exc:
            st.error(safe_text(f"{type(exc).__name__}: {exc}"))
        else:
            st.session_state[packed_key] = {
                "zip": data,
                "stats": stats,
                "digest": _decisions_digest(approvals, rows, hand_rows),
            }

    packed = st.session_state.get(packed_key)
    if packed:
        problems = packed["stats"].get("problems") or []
        if problems:
            st.warning(f"{len(problems)} {'place' if len(problems) == 1 else 'places'} could not be changed.")
            for problem in problems:
                st.caption(safe_text(problem))
        current = _decisions_digest(approvals, rows, hand_rows)
        if packed["digest"] != current:
            st.warning("Your decisions changed since this copy was made. Make the fixed scripts again.")
        st.download_button(
            "⬇ Download fixed_scripts.zip",
            packed["zip"],
            file_name="fixed_scripts.zip",
            mime="application/zip",
            key=f"dl_fixed|{run_id}",
            type="primary",
        )

    with st.expander("More files"):
        columns = st.columns(4)
        files = [
            ("full report (HTML)", run_dir / "report.html", "text/html"),
            ("all issues (CSV)", run_dir / "findings.csv", "text/csv"),
            ("voice cast list (CSV)", run_dir / "cast.csv", "text/csv"),
        ]
        for column, (label, path, mime) in zip(columns, files):
            if path.is_file():
                column.download_button(
                    label,
                    path.read_bytes(),
                    file_name=path.name,
                    mime=mime,
                    key=f"dl_{path.stem}|{run_id}",
                )
        columns[3].download_button(
            "my decisions (JSON)",
            approvals_json(approvals).encode("utf-8"),
            file_name="approvals.json",
            mime="application/json",
            key=f"dl_decisions|{run_id}",
        )


def main() -> None:
    st.set_page_config(page_title="Canon", layout="wide")
    goto = st.session_state.pop("goto", None)
    if goto in PAGES:
        st.session_state["page"] = goto
    st.session_state.setdefault("page", "Home")
    global _RUN_SLOT
    _RUN_SLOT = st.empty()
    _sidebar()

    page = st.segmented_control(
        "Go to", PAGES, key="page", label_visibility="collapsed"
    )
    if page not in PAGES:
        page = "Home"

    error = st.session_state.get("canon_error")
    if error:
        info = (
            ErrorInfo.from_dict(error)
            if isinstance(error, dict)
            else ErrorInfo("Canon stopped", str(error))
        )
        st.title("Canon")
        _show_error(info)
        st.caption("No scripts were changed. Fix the item above, then check again.")
        return

    state = st.session_state.get("canon_run")
    if page == "Home":
        _home()
    elif not state:
        _empty_state(page)
    elif page == "Review":
        _review(state)
    else:
        _download(state)


if __name__ == "__main__":
    main()
