import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import app as canon_app
from canon.issues import build_cards, issue_rows
from canon.parse import parse_show

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
SAMPLE = ROOT / "samples" / "ravenscar"


def upload(name: str, data: bytes):
    return SimpleNamespace(name=name, getvalue=lambda: data)


def test_build_approvals_writes_every_row_and_only_changed_canonicals():
    findings = [{"id": "F0001"}, {"id": "F0002"}, {"id": "F0003"}]

    approvals = canon_app.build_approvals(
        findings,
        {"F0001": True},
        {"N001": "Ravensgar", "N002": "Thorne"},
        {"N001": "Ravenscar", "N002": "Thorne"},
    )

    assert approvals == {
        "F0001": True,
        "F0002": False,
        "F0003": False,
        "canonical": {"N001": "Ravensgar"},
    }


def test_build_approvals_omits_canonical_when_nothing_changed():
    approvals = canon_app.build_approvals(
        [{"id": "F0001"}], {"F0001": False}, {"N001": "Ravenscar"}, {"N001": "Ravenscar"}
    )

    assert approvals == {"F0001": False}
    assert "canonical" not in approvals


def test_model_kwargs_maps_each_choice():
    assert canon_app.model_kwargs("Code only") == {"no_model": True}
    assert canon_app.model_kwargs("Gemini free") == {"model": "gemini/gemini-3.5-flash-lite"}
    assert canon_app.model_kwargs("DeepSeek") == {"model": "deepseek/deepseek-flash"}
    assert canon_app.model_kwargs("Custom", "openai/their-model", "https://example.test/v1") == {
        "model": "openai/their-model",
        "base_url": "https://example.test/v1",
    }


def test_model_kwargs_rejects_a_custom_route_without_a_provider():
    with pytest.raises(ValueError):
        canon_app.model_kwargs("Custom", "just-a-name")


def test_key_warning_flags_a_key_from_another_provider():
    assert canon_app.key_warning("DeepSeek", "fb0530f7-78c2-4472-aa9f-cd0ce5aaaaff")
    assert canon_app.key_warning("DeepSeek", "sk-abc") is None
    assert canon_app.key_warning("Gemini free", "AIzaSy-test") is None
    assert canon_app.key_warning("Gemini free", "AQ.Ab8-test") is None
    assert canon_app.key_warning("Gemini free", "sk-abc")
    assert canon_app.key_warning("Code only", "anything") is None


def test_a_bad_key_is_shown_as_a_readable_card(monkeypatch):
    from canon import llm

    def bad_key(*args, **kwargs):
        raise llm.LLMFailed(
            "DeepSeek rejected the API key (HTTP 401).",
            kind="auth",
            hint="Paste a valid DeepSeek key in the sidebar.",
            detail="Authentication Fails, Your api key: ****aaff is invalid",
        )

    monkeypatch.setattr("canon.pipeline.run", bad_key)
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code + AI").run()
    at.radio(key="model_choice").set_value("Gemini")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert any("rejected the API key" in error.value for error in at.error)
    assert any("What to do next" in markdown.value for markdown in at.markdown)
    assert any("DeepSeek" in markdown.value for markdown in at.markdown)
    assert at.session_state["canon_error"]["title"] == (
        "The model provider rejected the API key"
    )


def test_save_uploads_writes_txt_files_and_keeps_duplicates_apart(tmp_path):
    files = [upload("episode-1.txt", b"one"), upload("episode-1.txt", b"two")]

    folder = Path(canon_app.save_uploads(files, tmp_path / "input"))

    assert (folder / "episode-1.txt").read_bytes() == b"one"
    assert (folder / "episode-1-2.txt").read_bytes() == b"two"


def test_save_uploads_writes_one_zip(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("episode-1.txt", "one")
    path = Path(canon_app.save_uploads([upload("show.zip", buffer.getvalue())], tmp_path / "input"))

    assert path.suffix == ".zip" and zipfile.is_zipfile(path)


def test_save_uploads_rejects_a_zip_with_txt_files(tmp_path):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("episode-1.txt", "one")

    with pytest.raises(ValueError, match="either one .zip"):
        canon_app.save_uploads(
            [upload("show.zip", buffer.getvalue()), upload("episode-2.txt", b"two")], tmp_path
        )


def test_zip_patch_contains_the_patched_folder_diff_and_json(tmp_path):
    run = tmp_path / "run"
    (run / "patched").mkdir(parents=True)
    (run / "patched" / "episode-1.txt").write_text("fixed", encoding="utf-8")
    (run / "patch.diff").write_text("a diff", encoding="utf-8")
    (run / "patch.json").write_text(json.dumps({"applied": 1}), encoding="utf-8")

    with zipfile.ZipFile(io.BytesIO(canon_app.zip_patch(run))) as archive:
        assert sorted(archive.namelist()) == [
            "patch.diff",
            "patch.json",
            "patched/episode-1.txt",
        ]


def test_zip_patch_refuses_a_missing_patch(tmp_path):
    with pytest.raises(FileNotFoundError):
        canon_app.zip_patch(tmp_path)


def test_run_totals_reads_the_manifest():
    manifest = {
        "no_model": False,
        "model": ["gemini/gemini-3.5-flash-lite"],
        "cost_usd": 0.0,
        "llm": {
            "names": {"calls": 2, "cached": 1, "input_tokens": 10, "output_tokens": 5},
            "spelling": {"calls": 1, "cached": 0, "input_tokens": 3, "output_tokens": 2},
        },
    }

    assert canon_app.run_totals(manifest) == {
        "model": "gemini/gemini-3.5-flash-lite",
        "calls": 3,
        "cached": 1,
        "tokens_in": 13,
        "tokens_out": 7,
        "cost_usd": 0.0,
    }


def test_friendly_model_names_hide_the_route():
    assert canon_app.friendly_model("deepseek/deepseek-flash") == "DeepSeek"
    assert canon_app.friendly_model("gemini/gemini-3.5-flash-lite") == "Gemini"
    assert canon_app.friendly_model("fake/recorded") == "recorded AI answers"
    assert canon_app.friendly_model("openai/their-model") == "their-model"


def test_the_input_line_counts_spoken_lines():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()

    show = parse_show(SAMPLE)
    spoken = sum(1 for episode in show.episodes for beat in episode.beats if beat.kind == "line")
    scenes = sum(len(episode.scenes) for episode in show.episodes)
    expected = f"Read {len(show.episodes)} episodes · {spoken:,} spoken lines · {scenes} scenes."
    captions = [item.value for item in at.caption]

    assert expected in captions
    assert all("11181 lines" not in value for value in captions)


def test_the_app_survives_a_build_without_progress_reporting(monkeypatch):
    """A deploy can pair this app.py with an older canon.llm. Progress is cosmetic."""
    from canon import llm

    monkeypatch.delattr(llm, "set_progress", raising=False)

    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert not at.error
    assert at.session_state["canon_run"]["manifest"]["complete"] is True


def _click(at, label: str):
    button = next(item for item in at.button if item.label.startswith(label))
    return button.click()


def test_the_home_page_offers_the_one_click_sample():
    at = AppTest.from_file(str(APP), default_timeout=180).run()

    assert "Try the sample now" in [button.label for button in at.button]
    _click(at, "Try the sample now").run(timeout=180)

    assert not at.exception
    assert not at.error
    assert at.session_state["page"] == "Review"
    assert at.session_state["canon_run"]["checker"] == "Recorded AI"
    assert at.session_state["canon_run"]["manifest"]["complete"] is True

    # The demo uses the sample's recorded AI answers, so the one-click fix has work to do.
    fix_all = next(item for item in at.button if item.label.startswith("✓ Fix all ready"))
    assert not fix_all.disabled
    assert fix_all.label != "✓ Fix all ready (0 places)"
    fix_all.click().run(timeout=180)
    assert not at.exception
    assert any(
        "All 7 ready issues are set to be fixed (11 places). Next: look at Check first (2)."
        in item.value
        for item in at.success
    )
    run_id = at.session_state["canon_run"]["run_id"]
    ticked = [key for key in at.session_state if str(key).startswith(f"fix|{run_id}|") and at.session_state[key]]
    assert ticked


def test_the_app_runs_the_sample_offline_and_shows_cards_and_metrics():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert not at.error
    state = at.session_state["canon_run"]
    cards = build_cards(state["result"])
    assert [(m.label, m.value) for m in at.metric] == [
        ("Issues", str(len(cards))),
        ("Heard", "8"),
        ("Voice", "1"),
        ("Seen", "3"),
        ("Episodes", "4"),
    ]
    assert not at.tabs
    headers = [item.value for item in at.subheader]
    assert any(value.startswith("Ready to fix") for value in headers)
    assert any(value.startswith("Check first") for value in headers)
    assert any(value.startswith("Fix by hand") for value in headers)
    # Lanes are titles only; Fix by hand says to double check.
    assert any(value.startswith("Fix by hand (double check) (") for value in headers)
    shown = " ".join(item.value for item in at.caption) + " ".join(m.value for m in at.markdown)
    assert "One click: Fix all ready." not in shown
    assert "Read each card, then press Fix." not in shown
    assert any(value.startswith("Ready 0 of") for value in (item.value for item in at.caption))
    assert len([button for button in at.button if button.label == "Details"]) == len(cards)
    shown = " ".join(markdown.value for markdown in at.markdown)
    assert all(card.title in shown for card in cards)
    assert any("**Problem:**" in markdown.value for markdown in at.markdown)
    assert any("**Why this fix:**" in markdown.value for markdown in at.markdown)
    assert at.checkbox == []


def test_the_download_page_makes_the_fixed_zip():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()
    run_id = at.session_state["canon_run"]["run_id"]

    _click(at, "Fix these too").run()
    _click(at, "Next: download").run()
    _click(at, "Make fixed scripts").run()

    assert not at.exception
    assert not at.error
    packed = at.session_state[f"fixed|{run_id}"]
    with zipfile.ZipFile(io.BytesIO(packed["zip"])) as archive:
        names = archive.namelist()
    assert "CHANGES.csv" in names
    assert "changes.diff" in names
    assert "fix_by_hand.txt" in names
    assert any(name.startswith("fixed_scripts/") for name in names)
    assert any(button.label.startswith("⬇ Download fixed_scripts.zip") for button in at.download_button)


def test_the_download_page_has_one_summary_row_per_issue():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    _click(at, "Try the sample now").run(timeout=180)
    state = at.session_state["canon_run"]
    run_id = state["run_id"]
    cards = build_cards(state["result"])

    _click(at, "✓ Fix all ready").run()
    fix = {
        str(key)[len(f"fix|{run_id}|"):]: bool(value)
        for key, value in at.session_state.items()
        if str(key).startswith(f"fix|{run_id}|") and value
    }
    issues = issue_rows(cards, fix)
    _click(at, "Next: download").run()

    assert not at.exception
    summary = at.dataframe[0].value
    assert list(summary.columns) == ["Issue", "Kind", "Places", "Episodes"]
    assert len(summary) == len(issues) == 7
    assert summary["Places"].sum() == 11
    assert set(summary["Kind"]) == {"NAME", "VOICE", "SPOKEN TYPO", "FORMAT"}
    assert [label.label for label in at.expander if " · " in label.label] == [
        f"{item['issue']} · {item['places']} place{'s' if item['places'] != 1 else ''}"
        for item in issues
    ]


def test_details_dialog_keeps_decisions_when_it_closes():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()
    run_id = at.session_state["canon_run"]["run_id"]

    next(
        button for button in at.button
        if button.label == "Details" and "name:N003.1" in str(button.key)
    ).click().run()
    at.selectbox[0].set_value("Ravensgar").run()
    assert at.session_state[f"spelling|{run_id}|N003.1"] == "Ravensgar"

    next(
        button for button in at.button
        if button.label == "Details" and "name:N003.1" in str(button.key)
    ).click().run()
    at.checkbox[0].set_value(True).run()
    assert at.session_state[f"fix|{run_id}|F0001"] is True

    next(
        button for button in at.button
        if button.label == "Details" and "place:F0015" in str(button.key)
    ).click().run()
    at.radio(key=f"whand|{run_id}|place:F0015").set_value("Not a problem").run()
    assert at.session_state[f"hand|{run_id}|place:F0015"] == "Not a problem"
    assert not at.exception


def test_clear_all_and_a_new_check_clear_the_decisions():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()
    old_run = at.session_state["canon_run"]["run_id"]

    _click(at, "Fix these too").run()
    assert any(str(key).startswith(f"fix|{old_run}|") for key in at.session_state)

    _click(at, "Clear all").run()
    assert not [key for key in at.session_state if str(key).startswith(f"fix|{old_run}|")]

    _click(at, "Fix these too").run()
    at.button(key="run_button").click().run()
    new_run = at.session_state["canon_run"]["run_id"]
    assert new_run != old_run
    assert not [key for key in at.session_state if str(key).startswith(f"fix|{old_run}|")]
    assert not [key for key in at.session_state if str(key).startswith(f"fix|{new_run}|")]


def test_zip_fixed_puts_every_episode_under_fixed_scripts(tmp_path):
    run = tmp_path / "run"
    (run / "patched").mkdir(parents=True)
    (run / "patched" / "episode-1.txt").write_text("fixed", encoding="utf-8")
    (run / "patch.diff").write_text("a diff", encoding="utf-8")
    changes = [
        {"episode": 1, "time": "00:10.00", "where": "E01.B001", "was": "Ravenscourt", "now": "Ravenscar", "issue": "Ravenscourt → Ravenscar"}
    ]

    with zipfile.ZipFile(io.BytesIO(canon_app.zip_fixed(run, changes, []))) as archive:
        assert sorted(archive.namelist()) == [
            "CHANGES.csv",
            "changes.diff",
            "fix_by_hand.txt",
            "fixed_scripts/episode-1.txt",
        ]
        changes_text = archive.read("CHANGES.csv").decode("utf-8")
    assert "Ravenscourt" in changes_text and "Ravenscar" in changes_text


def test_model_kwargs_passes_a_reasoning_choice_through():
    assert canon_app.model_kwargs("Custom", "anthropic/claude-x", "", "high") == {
        "model": "anthropic/claude-x",
        "base_url": None,
        "reasoning": "high",
    }
    assert "reasoning" not in canon_app.model_kwargs("DeepSeek", reasoning="auto")
    assert canon_app.model_kwargs("Code only", reasoning="high") == {"no_model": True}


def test_before_after_strikes_the_old_word_and_bolds_the_new_one():
    line = canon_app._before_after("…he rode to Ravenscourt at dawn and wa…", "Ravenscourt", "Ravenscar")
    assert line == "…rode to ~~Ravenscourt~~ **Ravenscar** at dawn and…"


def test_before_after_matches_whole_words_only():
    line = canon_app._before_after("Edmundson met Edmund.", "Edmund", "Edward")
    assert "Edmundson met ~~Edmund~~ **Edward**" in line


def test_before_after_escapes_script_markdown():
    line = canon_app._before_after("*CAMERA:* pans to Ravenscourt", "Ravenscourt", "Ravenscar")
    assert line.startswith("\*CAMERA\:\*")


def test_clock_shows_minutes_and_seconds():
    assert canon_app._clock("00:22.80") == "0:22"
    assert canon_app._clock("01:05.00") == "1:05"
    assert canon_app._clock("bad") == "bad"


def test_my_ai_key_without_a_key_asks_for_one_and_does_not_run():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code + AI").run()
    at.radio(key="model_choice").set_value("My AI key").run()
    at.button(key="run_button").click().run()

    assert not at.exception
    assert any("Paste an API key first" in error.value for error in at.error)
    assert "canon_run" not in at.session_state or not at.session_state["canon_run"]


def test_my_ai_key_connects_and_the_review_says_what_the_ai_changed(monkeypatch):
    from canon import connect as connect_module

    seen = {}

    def fake_connect(text, probe=True, get=None):
        seen["text"], seen["probe"] = text, probe
        return connect_module.Connection(
            True, "ok", provider="deepseek", label="DeepSeek", kind="fake", key="sk-test",
            model="recorded", models=["recorded"], tried=[("DeepSeek", True)], how="the key's shape",
        )

    monkeypatch.setattr(connect_module, "connect", fake_connect)
    monkeypatch.setattr("canon.__main__.check_model", lambda *a, **k: (True, "OK in 0.1s"))
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code + AI").run()
    at.radio(key="model_choice").set_value("My AI key").run()
    at.text_input(key="api_key").set_value("sk-test").run()
    at.button(key="run_button").click().run()

    assert not at.exception
    assert not at.error
    assert seen["text"].startswith("sk-test")
    assert seen["probe"] is True
    state = at.session_state["canon_run"]
    assert state["checker"] == "recorded via DeepSeek"
    assert state["label"] == "Sample show"
    assert state["manifest"]["model"][0] == "fake/recorded"
    info = " ".join(item.value for item in at.info)
    assert "**What the AI changed:**" in info
    assert "now one click in Ready to fix" in info


def test_ai_changes_is_empty_for_a_code_only_run():
    from canon.issues import ai_changes

    assert ai_changes({"manifest": {"no_model": True, "model": []}}, []) == []


def test_ai_changes_counts_kept_apart_cleared_confirmed_and_unsure():
    from canon.issues import ai_changes

    ai = SimpleNamespace(detector="names", source="ai")
    unsure = SimpleNamespace(detector="speakers", source="check")
    cards = [
        SimpleNamespace(lane="ready", findings=(ai,)),
        SimpleNamespace(lane="ready", findings=(ai,)),
        SimpleNamespace(lane="check", findings=(unsure,)),
    ]
    result = {
        "manifest": {"model": ["deepseek/deepseek-flash"]},
        "apart": [
            {"candidate": "N1", "spellings": ["Noble"]},
            {"candidate": "N1", "spellings": ["Nobleman"]},
            {"candidate": "N2", "spellings": ["Ash"]},
        ],
        "verdicts": [{"word": "Ravenscar", "verdict": "name"}, {"word": "recieve", "verdict": "typo"}],
    }
    assert ai_changes(result, cards) == [
        "kept 1 set of look-alike names apart (e.g. Noble and Nobleman: different names)",
        "cleared 1 spell-checker word as correct (e.g. Ravenscar)",
        "confirmed 2 fixes, now one click in Ready to fix",
        "was unsure about 1, left in Check first for you",
    ]


def test_a_key_that_will_not_connect_still_checks_with_code_only_and_says_why(monkeypatch):
    from canon import connect as connect_module

    monkeypatch.setattr(
        connect_module,
        "connect",
        lambda text, probe=True, get=None: connect_module.Connection(
            False, "DeepSeek did not accept this key (the key was not accepted).", tried=[("DeepSeek", False)]
        ),
    )
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()
    first_run = at.session_state["canon_run"]["run_id"]

    at.radio(key="method").set_value("Code + AI").run()
    at.radio(key="model_choice").set_value("My AI key").run()
    at.text_input(key="api_key").set_value("sk-wrong")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert [e.value for e in at.error] == [e.value for e in at.sidebar.error]  # only the key panel says it failed
    state = at.session_state["canon_run"]
    assert state["run_id"] != first_run  # a fresh check, never the old results
    assert state["checker"] == "Code only (AI not connected)"
    shown = " ".join(w.value for w in at.warning)
    assert "Canon could not connect to your AI" in shown
    assert "DeepSeek did not accept" in shown
    assert any(m.label == "Issues" for m in at.metric)


def test_details_for_a_time_card_show_both_scenes_and_the_heading_that_changes():
    from canon.pipeline import run as run_canon

    import tempfile

    result = run_canon(str(SAMPLE), tempfile.mkdtemp(), model="fake/recorded")
    time_card = next(c for c in build_cards(result) if c.kind == "time")
    facts = canon_app.scene_facts(str(SAMPLE))
    lines = canon_app.cut_lines(time_card, facts)

    assert lines[0].startswith("**Before the cut** · Ep 1 scene 2")
    assert any(line.startswith("**After the cut** · Ep 2 scene 1") for line in lines)
    assert any(line.startswith("**Episode 2 notes:**") for line in lines)
    fix = next(f for f in time_card.findings if f.edit)
    box = canon_app._place_line(fix)
    assert box.startswith("**Ep 2 scene 1** heading (cut Ep 1 → Ep 2)")
    assert "~~DAY~~ **NIGHT**" in box


def test_code_only_hides_the_model_choice():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="method").set_value("Code only").run()
    assert not [r for r in at.radio if r.key == "model_choice"]
    at.radio(key="method").set_value("Code + AI").run()
    assert [r for r in at.radio if r.key == "model_choice"]


def test_when_the_ai_fails_mid_check_the_code_only_results_show_with_a_note(monkeypatch):
    import canon.pipeline as pipeline
    from canon import llm

    real_run = pipeline.run

    def flaky(input_source, out_dir, **kwargs):
        if kwargs.get("no_model"):
            return real_run(input_source, out_dir, **kwargs)
        raise llm.LLMFailed(
            "Gemini returned HTTP 429.", kind="quota", hint="Wait for the quota to reset.",
        )

    monkeypatch.setattr("canon.pipeline.run", flaky)
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code + AI").run()
    at.radio(key="model_choice").set_value("Gemini")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert not at.error
    assert at.session_state["canon_run"]["checker"] == "Code only (AI stopped)"
    warning = " ".join(w.value for w in at.warning)
    assert "The AI stopped" in warning and "Code only results" in warning
    assert any(m.label == "Issues" for m in at.metric)



def test_files_without_scenes_get_a_warning_not_silence(monkeypatch):
    from canon.models import Episode, Show

    # The app's own read of the input (for the summary line) finds no scenes.
    monkeypatch.setattr("canon.parse.parse_show", lambda *a, **k: Show(title="x", episodes=[Episode(num=1)]))
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code only")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert any("found no scenes or spoken lines" in w.value for w in at.warning)


def test_gemini_without_any_key_says_so_plainly_and_checks_with_code(monkeypatch):
    for name in ("GEMINI_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("streamlit.secrets", {}, raising=False)
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code + AI").run()
    assert any("Needs a Gemini key" in c for r in at.radio if r.key == "model_choice" for c in (r.proto.captions or []))
    at.radio(key="model_choice").set_value("Gemini")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert at.session_state["canon_run"]["checker"] == "Code only (no Gemini key)"
    assert any("no Gemini key stored" in w.value for w in at.warning)


def test_ask_the_ai_fresh_ignores_saved_answers_for_that_check_only(monkeypatch):
    from canon import llm

    seen = []

    def spy(input_source, out_dir, **kwargs):
        seen.append(llm.READ_CACHE)
        raise RuntimeError("stop here")

    monkeypatch.setattr("canon.pipeline.run", spy)
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("Code + AI").run()
    at.radio(key="model_choice").set_value("Gemini").run()
    at.toggle(key="fresh").set_value(True)
    at.button(key="run_button").click().run()
    at.toggle(key="fresh").set_value(False)
    at.button(key="run_button").click().run()

    assert seen[0] is False  # fresh: saved answers ignored
    assert True in seen[1:]  # off again: saved answers used
    assert llm.READ_CACHE is True  # always restored


def test_ai_only_shows_a_list_and_offers_no_fixed_scripts(monkeypatch):
    import canon.ai_only as ai_only

    def fake(input_source, model, base_url=None, api_key_env=None, run_dir=None):
        return {
            "findings": [{"detector": "names", "ep": 2, "scene": 1, "found": "Thorn", "suggestion": "Thorne", "context": "x"}],
            "model": model, "seconds": 1.0, "calls": 1, "cached": 0, "cost_usd": 0.0,
            "prompt_tokens_estimate": 2860,
        }

    monkeypatch.setattr(ai_only, "ask_whole_show", fake)
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    at.radio(key="input_mode").set_value("Sample show")
    at.radio(key="method").set_value("AI only").run()
    at.radio(key="model_choice").set_value("Gemini")
    at.button(key="run_button").click().run()

    assert not at.exception
    assert not at.error
    assert [(m.label, m.value) for m in at.metric] == [("Mistakes the AI listed", "1")]
    assert any("a list, not fixes" in item.value for item in at.info)
    assert at.dataframe[0].value["Found"].tolist() == ["Thorn"]

    at.segmented_control(key="page").set_value("Download").run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert "Make fixed scripts" not in labels
    assert any("no fixed script" in md.value for md in at.markdown)


