"""AI only: the whole show in one prompt, "find the mistakes". For comparison with Code + AI.

It is the benchmark's B2 baseline, run with whichever model the person chose. It returns a
list, not fixes: the model does not point at exact places, so nothing can be changed in
one click.
"""

from __future__ import annotations

import time
from pathlib import Path

from . import llm
from .bench import PROMPTS, BaselineOut, baseline_findings
from .parse import read_input
from .pipeline import cost_usd

KIND_WORDS = {"names": "Name", "speakers": "Voice label", "joins": "Time or place", "spelling": "Spoken typo"}


def whole_show_prompt(input_source: str) -> str:
    instructions = (PROMPTS / "baseline_show.txt").read_text(encoding="utf-8")
    files = read_input(input_source)
    return instructions + "".join(f"\n\n===== FILE: {name} =====\n{text}" for name, text in files)


def ask_whole_show(
    input_source: str,
    model: str,
    base_url: str | None = None,
    api_key_env: str | None = None,
    run_dir: str | Path | None = None,
) -> dict:
    """One model call over the whole show. Raises on failure, like the main pipeline."""
    prompt = whole_show_prompt(input_source)
    llm.reset_stats()
    llm.set_run_dir(run_dir)
    started = time.time()
    try:
        answer = llm.run_one(
            "baseline",
            lambda: llm.generate(
                "baseline",
                prompt,
                BaselineOut,
                models=[model],
                base_url=base_url,
                api_key_env=api_key_env,
                no_fallback=True,
            ),
        )
    finally:
        llm.set_run_dir(None)
    stats = llm.get_stats()
    findings = baseline_findings(answer)
    return {
        "findings": findings,
        "model": model,
        "seconds": round(time.time() - started, 1),
        "calls": stats.get("baseline", {}).get("calls", 0),
        "cached": stats.get("baseline", {}).get("cached", 0),
        "cost_usd": cost_usd(stats),
        "prompt_tokens_estimate": len(prompt) // 4,
    }


def rows(result: dict) -> list[dict]:
    """The AI's findings as table rows a person can read."""
    out = []
    for f in result.get("findings") or []:
        out.append(
            {
                "Kind": KIND_WORDS.get(f.get("detector", ""), f.get("detector", "")),
                "Episode": f.get("ep") or "",
                "Scene": f.get("scene") or "",
                "Found": f.get("found", ""),
                "AI suggests": f.get("suggestion", ""),
                "Why (AI)": f.get("context", ""),
            }
        )
    return out
