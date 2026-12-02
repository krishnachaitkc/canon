from pathlib import Path

import pytest

import app as canon_app
from canon.issues import (
    BANNED,
    all_text,
    apart_lines,
    build_cards,
    by_hand_rows,
    change_rows,
    check_places,
    decided_count,
    download_summary,
    is_decided,
    issue_rows,
    metrics,
    progress_text,
    ready_places,
    status,
    tick,
    will_fix_count,
)
from canon.models import Candidate, Edit, Finding, NameGroup
from canon.pipeline import run

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "ravenscar"


@pytest.fixture(scope="module")
def offline(tmp_path_factory):
    return run(str(SAMPLE), str(tmp_path_factory.mktemp("offline")), no_model=True)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    return run(str(SAMPLE), str(tmp_path_factory.mktemp("recorded")), model="fake/recorded")


def card(cards, key):
    return next(item for item in cards if item.id == key)


def test_every_finding_lands_in_exactly_one_card(offline, recorded):
    for result in (offline, recorded):
        cards = build_cards(result)
        placed = [fid for item in cards for fid in item.places]
        ids = [finding.id for finding in result["findings"]]
        assert sorted(placed) == sorted(ids)
        assert len(placed) == len(set(placed))


def test_one_card_per_name_and_voice_set(recorded):
    cards = build_cards(recorded)

    names = [item for item in cards if item.kind == "name"]
    voices = [item for item in cards if item.kind == "voice"]
    assert {item.group_id for item in names} == {"N002.1", "N003.1", "N004.1"}
    assert {item.group_id for item in voices} == {"S001", "S002"}
    assert card(cards, "voice:S001").sentence.startswith("One person under several labels")


def test_every_card_sits_in_the_right_lane(offline, recorded):
    for result in (offline, recorded):
        for item in build_cards(result):
            fixable = [f for f in item.findings if f.edit and f.edit.new != f.edit.old]
            assert item.fixable == tuple(f.id for f in fixable)
            if item.lane == "ready":
                assert fixable
                # AI-confirmed, or a header-capitals fix (a sure rule: only the label changes).
                assert item.kind == "format" or all(
                    f.source == "ai" and f.confidence in ("high", "medium") for f in item.findings
                )
            elif item.lane == "check":
                assert fixable
                assert not all(
                    f.source == "ai" and f.confidence in ("high", "medium") for f in item.findings
                )
            else:
                assert item.lane == "hand"
                assert not fixable


def test_the_sample_splits_into_the_three_lanes(recorded):
    cards = build_cards(recorded)
    lanes = {item.lane for item in cards}

    assert lanes == {"ready", "check", "hand"}
    assert card(cards, "time:E02.S01.time|DAY|NIGHT").lane == "check"
    assert card(cards, "place:F0012").lane == "hand"
    assert card(cards, "format:4").lane == "ready"
    assert card(cards, "name:N003.1").lane == "ready"


def test_titles_and_sentences_come_from_the_data(recorded):
    cards = build_cards(recorded)
    ravens = card(cards, "name:N003.1")
    lord = card(cards, "voice:S002")
    typo = card(cards, "typo:word:seizzure")
    time = card(cards, "time:E02.S01.time|DAY|NIGHT")
    place = card(cards, "place:F0012")
    fmt = card(cards, "format:4")

    assert ravens.title == "Ravenscourt, Ravensgar → Ravenscar"
    assert ravens.sentence == (
        "'Ravenscourt', 'Ravensgar' look like 'Ravenscar'. Two places, three spellings: "
        "viewers hear all three."
    )
    assert lord.title == "LORD EDMUND → EDMUND"
    assert lord.sentence == (
        "LORD EDMUND speaks 3 lines that belong to EDMUND. Two labels mean two voices for one person."
    )
    assert typo.title == "'seizzure' → 'seizure'"
    assert typo.sentence == "'seizzure' in a spoken line (E02 00:23). Fix: 'seizure'."
    assert time.sentence == (
        "E01 S02 is NIGHT. E02 S01 continues the same moment but says DAY. Fix: E02 S01 → NIGHT."
    )
    assert place.sentence == (
        "The same moment is a cottage before the cut and a cabin after it. "
        "Pick one and fix the heading."
    )
    assert fmt.sentence == "E04 writes 'SCENE HEADING' where other episodes write 'Scene heading'."


def test_the_no_ai_typo_says_it_is_a_dictionary_guess(offline):
    typo = card(build_cards(offline), "typo:word:seizzure")

    assert typo.how_found == "You decide"
    assert typo.sentence.endswith("Dictionary guess. Old words like 'gaol' are real.")
    assert typo.problem == "'seizzure' is not an English word, so the voice would say it wrong."
    assert typo.why == (
        "Closest dictionary word. Old words like 'gaol' are real, so check first."
    )


def test_every_card_says_what_is_wrong_and_why(offline, recorded):
    for result in (offline, recorded):
        for item in build_cards(result):
            assert item.problem, item.id
            assert item.why, item.id


def test_the_name_card_counts_each_spelling(recorded):
    ravens = card(build_cards(recorded), "name:N003.1")

    assert ravens.problem == (
        "One name is spelled 3 ways: Ravenscar (5), Ravenscourt (1), Ravensgar (1). "
        "Viewers would hear all three."
    )
    assert ravens.why == (
        "The AI checked that these are one name. 'Ravenscar' is used most (5 of 7 times), "
        "so Canon suggests it. You can pick another in Details."
    )


def test_the_voice_card_counts_each_label(recorded):
    cards = build_cards(recorded)
    lord = card(cards, "voice:S002")
    disguise = card(cards, "voice:S001")

    assert lord.problem == (
        "One character speaks under 2 labels: EDMUND (6 lines) and LORD EDMUND (3 lines). "
        "Each label gets its own voice, so one person would sound like two people."
    )
    assert lord.why == (
        "The AI checked that these are one person. 'EDMUND' is used most (6 of 9 lines), "
        "so Canon suggests it. You can pick another in Details."
    )
    assert disguise.problem == (
        "HOODED FIGURE and MARGARET are the same person, so they should share one voice. "
        "With two labels, they would sound like two people."
    )
    assert disguise.why == (
        "Give them one voice. The AI thinks the different label may be on purpose (for example, "
        "to keep who it is a mystery), so Canon does not rename it. If it is not on purpose, "
        "rename it yourself."
    )


def test_the_time_card_names_the_notes_and_the_caution(recorded):
    time = card(build_cards(recorded), "time:E02.S01.time|DAY|NIGHT")

    # The cabin, then the hall gates: the place changes, so the card says why it may be fine.
    assert time.problem == (
        "The notes say E02 picks up immediately after E01, but E01 S2 is NIGHT and E02 S1 "
        "is DAY. The sky would jump from night to day in the same moment. "
        "But the place changes (TIMBER CABIN → HALL GATES), so time may have passed. "
        "If so, this is not a mistake: leave it."
    )
    assert time.why == (
        "Only if it really is the same moment: E02 S1 continues E01 S2, which is NIGHT, "
        "so it becomes NIGHT too."
    )


def _flip(fid, where, found, source="rule", suggestion="heading CONTINUOUS, but the time of day flips."):
    return Finding(
        id=fid, detector="joins", severity="visible", source=source,
        confidence="high" if source == "rule" else "low", ep=23, scene=1, start="00:00.00",
        where=where, found=found, suggestion=suggestion, group="time",
        edit=Edit(at="E23.S01.time", old="NIGHT", new="DAY"),
    )


def test_a_certain_flip_lists_the_scenes_and_has_no_doubt():
    from canon.issues import _card_key, _time_card

    findings = [
        _flip("F0243", "E22 S04 -> E23 S01", "DAY (CONTINUOUS) -> NIGHT (NIGHT)"),
        _flip("F0244", "E23 S01 -> E24 S01", "NIGHT (NIGHT) -> DAY (DAY)"),
    ]
    time = _time_card(_card_key(findings[0]), findings)

    assert time.problem == (
        "E22 S4 is DAY, E23 S1 is NIGHT and E24 S1 is DAY, but the script says they are one "
        "continuous moment. The sky would go from day to night and back."
    )
    assert time.why == "Two of the three scenes are DAY, so changing only E23 S1 makes them all match."


def test_one_certain_cut_is_enough_to_drop_the_doubt():
    from canon.issues import _card_key, _time_card

    findings = [
        _flip("F0243", "E22 S04 -> E23 S01", "DAY (CONTINUOUS) -> NIGHT (NIGHT)"),
        _flip("F0244", "E23 S01 -> E24 S01", "NIGHT (NIGHT) -> DAY (DAY)", source="check",
              suggestion="heading CONTINUOUS, but the time of day flips. The place changes across "
              "the cut, so time may have passed. Check before fixing."),
    ]
    time = _time_card(_card_key(findings[0]), findings)

    assert "time may have passed" not in time.problem
    assert not time.why.startswith("Only if")


def test_the_place_and_format_cards_say_what_to_do(recorded):
    cards = build_cards(recorded)
    place = card(cards, "place:F0012")
    fmt = card(cards, "format:4")

    assert place.problem == (
        "In one continuous moment the building is a cottage before the cut and a cabin "
        "after it. The video would draw two different buildings."
    )
    assert place.why == (
        "E01 S01's description calls it a cottage, but E01 S02's heading calls it a cabin. "
        "Too few scenes to tell which is right: pick one name and edit that line or heading."
    )
    assert fmt.problem == (
        "E04 writes SCENE HEADING in capitals; the other 3 episodes write 'Scene heading'."
    )
    assert fmt.why == (
        "Only the label's capitals change, to match the other 3 episodes. Tools that read "
        "scripts by these labels would otherwise miss this episode."
    )


def test_the_typo_card_says_what_the_voice_would_say(recorded):
    typo = card(build_cards(recorded), "typo:word:seizzure")

    assert typo.problem == "'seizzure' is not an English word, so the voice would say it wrong."
    assert typo.why == "The AI read the line and suggests 'seizure'."


def _unsure_name():
    return _finding(
        id="F0001",
        detector="names",
        severity="visible",
        source="check",
        confidence="low",
        ep=0,
        scene=0,
        where="N009",
        found="Alpha / Alfa",
        group="names:N009",
        edit=None,
    )


def _veto_voice():
    return _finding(
        id="F0002",
        detector="speakers",
        severity="voice",
        source="rule",
        confidence="high",
        ep=4,
        scene=1,
        where="E04 S01 00:34.80",
        found="ALPHA matched to ALFA, but both speak in E04 S01 00:34.80",
        group="veto:ALPHA",
        edit=None,
    )


def test_unsure_and_veto_cards_say_what_to_do():
    cards = build_cards(
        {
            "findings": [_unsure_name(), _veto_voice()],
            "name_groups": [],
            "speaker_groups": [],
        }
    )
    unsure = next(item for item in cards if item.kind == "name")
    veto = next(item for item in cards if item.kind == "voice")

    assert unsure.problem == "The AI could not tell whether Alpha and Alfa are one name."
    assert unsure.why == "If they are, give them one name. If not, leave both."
    assert veto.problem == (
        "ALPHA was matched to ALFA, but both speak in E04 S1, so they may be two people."
    )
    assert veto.why == "If so, give one of them a new label."


def test_the_name_card_says_when_the_ai_picked_a_less_used_spelling():
    result = {
        "findings": [
            _finding(
                id="F0001",
                detector="names",
                severity="audible",
                source="ai",
                confidence="high",
                where="E01.B001",
                found="Alfa",
                suggestion="Alpha",
                group="N005.1",
                edit=Edit(at="E01.B001", old="Alfa", new="Alpha"),
            )
        ],
        "name_groups": [
            NameGroup(
                id="N005.1",
                candidate="N005",
                spellings=["Alpha", "Alfa"],
                keys=["alpha", "alfa"],
                canonical="Alpha",
                same_entity=True,
                source="ai",
            )
        ],
        "speaker_groups": [],
        "candidates": [
            Candidate(
                id="N005",
                keys=["alpha", "alfa"],
                spellings={"Alfa": 5, "Alpha": 1},
                spoken={"Alfa": 4, "Alpha": 1},
                links=[],
            )
        ],
    }
    name = build_cards(result)[0]

    assert name.problem == (
        "One name is spelled 2 ways: Alpha (1), Alfa (5). Viewers would hear both."
    )
    assert name.why == (
        "The AI checked that these are one name. The AI picked 'Alpha' (1 of 6 times), not "
        "the most used one. You can pick another in Details."
    )


def test_the_format_card_lists_every_label_in_one_episode():
    rows = [
        _finding(id="F0001", detector="format", severity="notes", ep=6, where="Scene heading", found="SCENE HEADING", suggestion="Scene heading", context="49 episodes write 'Scene heading'", group="format:Scene heading", edit=None),
        _finding(id="F0002", detector="format", severity="notes", ep=6, where="Scene start", found="SCENE START", suggestion="Scene start", context="49 episodes write 'Scene start'", group="format:Scene start", edit=None),
        _finding(id="F0003", detector="format", severity="notes", ep=6, where="Scene end", found="SCENE END", suggestion="Scene end", context="49 episodes write 'Scene end'", group="format:Scene end", edit=None),
        _finding(id="F0004", detector="format", severity="notes", ep=6, where="Actions and dialogue", found="ACTIONS AND DIALOGUE", suggestion="Actions and dialogue", context="49 episodes write 'Actions and dialogue'", group="format:Actions and dialogue", edit=None),
    ]
    fmt = build_cards({"findings": rows, "name_groups": [], "speaker_groups": []})[0]

    assert "SCENE HEADING" in fmt.problem
    assert "SCENE START" in fmt.problem
    assert "SCENE END" in fmt.problem
    assert "ACTIONS AND DIALOGUE" in fmt.problem
    assert "the other 49 episodes write them as 'Scene heading', 'Scene start', " in fmt.problem
    assert "'Scene end' and 'Actions and dialogue'" in fmt.problem


def test_kept_apart_pairs_are_one_line_without_ids(recorded):
    lines = apart_lines(recorded)

    assert lines == [
        "Hartwell · Hartley: the AI judged these to be different names. No change."
    ]
    assert not any("N001" in line for line in lines)


def test_kept_apart_drops_spellings_shown_on_a_card():
    result = {
        "findings": [
            _finding(
                id="F0001",
                detector="names",
                severity="audible",
                source="ai",
                confidence="high",
                where="E01.B001",
                found="Ravenscourt",
                suggestion="Ravenscar",
                group="N001.1",
                edit=Edit(at="E01.B001", old="Ravenscourt", new="Ravenscar"),
            )
        ],
        "name_groups": [
            NameGroup(
                id="N001.1",
                candidate="N001",
                spellings=["Ravenscar", "Ravenscourt"],
                keys=["ravenscar", "ravenscourt"],
                canonical="Ravenscar",
                same_entity=True,
                source="ai",
            )
        ],
        "speaker_groups": [],
        "apart": [
            {"candidate": "N001", "spellings": ["Ravenscar"]},
            {"candidate": "N001", "spellings": ["Ravenscourt"]},
            {"candidate": "N002", "spellings": ["Thorne", "Thorn"]},
        ],
    }

    assert apart_lines(result) == [
        "Thorne · Thorn: the AI judged these to be different names. No change."
    ]


def test_no_banned_word_appears_in_card_text(offline, recorded):
    for result in (offline, recorded):
        for text in all_text(build_cards(result)):
            for term in BANNED:
                assert term not in text.lower(), text


def test_status_transitions_on_a_name_card(offline):
    ravens = card(build_cards(offline), "name:N003.1")
    first, second = ravens.fixable

    assert status(ravens) == "Not decided"
    assert not is_decided(ravens)

    assert status(ravens, {first: True}) == "Fixing 1 of 2"
    assert is_decided(ravens, {first: True})
    assert status(ravens, {first: True, second: True}) == "Fixing 2 of 2"
    assert status(ravens, {first: False, second: False}) == "Keep as written"
    assert is_decided(ravens, {first: False, second: False})
    assert status(ravens, {first: False, second: False}, {ravens.id: "by_hand"}) == "Will fix by hand"
    assert status(ravens, hand={ravens.id: "not_a_problem"}) == "Not a problem"


def test_a_by_hand_card_has_no_ticks_and_takes_a_choice(recorded):
    place = card(build_cards(recorded), "place:F0012")

    assert place.fixable == ()
    assert status(place) == "Not decided"
    assert status(place, hand={place.id: "by_hand"}) == "Will fix by hand"
    assert status(place, hand={place.id: "not_a_problem"}) == "Not a problem"


def test_fix_all_ready_ticks_exactly_the_ready_places(recorded):
    cards = build_cards(recorded)
    ready = ready_places(cards)
    checked = tick(cards, {}, "ready")

    assert len(ready) == 11
    assert set(checked) == set(ready)
    assert all(checked.values())
    assert not set(checked) & set(check_places(cards))
    assert will_fix_count(cards, checked) == 11


def test_fix_these_too_ticks_exactly_the_check_lane(recorded):
    cards = build_cards(recorded)
    checked = tick(cards, tick(cards, {}, "ready"), "check")

    assert len(set(checked) - set(ready_places(cards))) == 1
    assert set(check_places(cards)) <= set(checked)
    assert card(cards, "time:E02.S01.time|DAY|NIGHT").fixable[0] in checked


def test_progress_uses_cards_and_ticked_places(recorded):
    cards = build_cards(recorded)
    checked = tick(cards, {}, "ready")

    assert decided_count(cards) == 0
    assert progress_text(cards) == (
        "Ready 0 of 7 · Check first 0 of 1 · Fix by hand 0 of 3 · 0 places will be fixed"
    )
    assert decided_count(cards, checked) == 7
    assert progress_text(cards, checked) == (
        "Ready 7 of 7 · Check first 0 of 1 · Fix by hand 0 of 3 · 11 places will be fixed"
    )
    assert metrics(cards)["issues"] == 11
    assert metrics(cards)["episodes"] == 4
    assert sum(metrics(cards)[key] for key in ("heard", "voice", "seen", "notes")) == 11


def test_the_change_list_holds_every_ticked_place(recorded):
    cards = build_cards(recorded)
    checked = tick(cards, {}, "ready")
    rows = change_rows(cards, checked)

    assert len(rows) == 11
    assert rows[0]["issue"] == "LORD EDMUND → EDMUND"
    assert rows[0]["was"] == "LORD EDMUND" and rows[0]["now"] == "EDMUND"
    assert any(row["was"] == "Ravenscourt" and row["now"] == "Ravenscar" for row in rows)
    assert all(row["episode"] for row in rows)
    assert change_rows(cards, {}) == []


def test_a_changed_spelling_moves_the_change_list(recorded):
    cards = build_cards(recorded)
    checked = tick(cards, {}, "ready")
    rows = change_rows(cards, checked, {"N003.1": "Ravensgar"})

    ravens = [row for row in rows if row["issue"].endswith("→ Ravenscar")]
    assert ravens and {row["now"] for row in ravens} == {"Ravensgar"}


def test_the_by_hand_list_holds_only_cards_marked_by_hand(recorded):
    cards = build_cards(recorded)
    place = card(cards, "place:F0012")

    assert by_hand_rows(cards, {}) == []
    rows = by_hand_rows(cards, {place.id: "by_hand", card(cards, "format:4").id: "not_a_problem"})
    assert len(rows) == 1
    assert rows[0]["title"] == "cottage or cabin?"


def test_the_download_summary_counts_places_episodes_and_issues(recorded):
    cards = build_cards(recorded)
    checked = tick(cards, {}, "ready")
    hand = {card(cards, "place:F0012").id: "by_hand"}

    assert download_summary(cards, checked, hand) == (
        "Fixing 11 places in 3 episodes across 7 issues. "
        "Not changed: 1 check-first and 3 by-hand issues. "
        "Your original files are not changed."
    )


def test_the_download_has_one_row_per_issue(recorded):
    cards = build_cards(recorded)
    checked = tick(cards, {}, "ready")
    issues = issue_rows(cards, checked)

    assert len(issues) == 7
    assert sum(item["places"] for item in issues) == 11
    assert all(item["kind"] and item["episodes"] and item["rows"] for item in issues)
    assert issues[0]["issue"] == "LORD EDMUND → EDMUND"
    assert issues[0]["episodes"] == (3,)
    assert all(row["where_label"] in ("Heard", "Seen", "Voice", "Notes") for item in issues for row in item["rows"])
    assert all("context" in row for item in issues for row in item["rows"])


def test_approvals_from_decisions_equal_the_expected_json(recorded):
    cards = build_cards(recorded)
    checked = tick(cards, {}, "ready")
    defaults = {group.id: group.canonical for group in result_groups(recorded)}
    overrides = {"N003.1": "Ravensgar"}

    approvals = canon_app.build_approvals(
        [finding.model_dump() for finding in recorded["findings"]], checked, overrides, defaults
    )

    expected = {finding.id: False for finding in recorded["findings"]}
    for fid in ready_places(cards):
        expected[fid] = True
    expected["canonical"] = {"N003.1": "Ravensgar"}
    assert approvals == expected
    assert len(approvals) == len(recorded["findings"]) + 1


def _finding(**overrides):
    values = {
        "id": "F0001",
        "detector": "joins",
        "severity": "visible",
        "source": "rule",
        "confidence": "high",
        "ep": 2,
        "scene": 1,
        "start": "00:00.00",
        "where": "E01 S02 -> E02 S01",
        "found": "NIGHT (CONTINUOUS) -> DAY (DAY)",
        "suggestion": "",
        "context": "",
        "group": "time",
        "edit": Edit(at="E02.S01.time", old="DAY", new="NIGHT"),
    }
    values.update(overrides)
    return Finding(**values)


def test_identical_time_fixes_merge_into_one_card():
    cards = build_cards(
        {
            "findings": [
                _finding(id="F0001"),
                _finding(id="F0002", where="E02 S02 -> E02 S03", ep=2, scene=3),
            ],
            "name_groups": [],
            "speaker_groups": [],
        }
    )

    assert len(cards) == 1
    # Code-proven (a certain cut, one shared fix): Ready, like the format card.
    assert cards[0].kind == "time" and cards[0].lane == "ready"
    assert cards[0].places == ("F0001", "F0002")
    assert cards[0].sentence.startswith("Two cuts continue the same moment")


def test_format_rows_for_one_episode_share_one_card():
    rows = [
        _finding(id="F0001", detector="format", severity="notes", ep=4, where="Scene heading", found="SCENE HEADING", suggestion="Scene heading", group="format:Scene heading", edit=None),
        _finding(id="F0002", detector="format", severity="notes", ep=4, where="Scene start", found="SCENE START", suggestion="Scene start", group="format:Scene start", edit=None),
        _finding(id="F0003", detector="format", severity="notes", ep=5, where="Scene heading", found="SCENE HEADING", suggestion="Scene heading", group="format:Scene heading", edit=None),
    ]
    cards = build_cards({"findings": rows, "name_groups": [], "speaker_groups": []})

    assert sorted(len(card.places) for card in cards) == [1, 2]
    assert all(card.lane == "hand" for card in cards)
    by_id = {card.id: card for card in cards}
    assert by_id["format:4"].places == ("F0001", "F0002")
    assert "in two places" in by_id["format:4"].sentence
    assert by_id["format:5"].places == ("F0003",)


def test_the_badges_say_how_each_card_was_found(offline, recorded):
    found = {card.how_found for card in build_cards(offline) + build_cards(recorded)}

    assert found == {"No-AI guess", "Rule", "You decide", "AI · high", "AI · medium"}


def result_groups(result):
    return list(result["name_groups"]) + list(result["speaker_groups"])


def test_a_title_is_not_a_disguise():
    from canon.judge import shares_a_name

    assert shares_a_name(["EDMUND", "LORD EDMUND"])
    assert shares_a_name(["LADY JULIANA", "JULIANA"])
    assert not shares_a_name(["HOODED FIGURE", "MARGARET"])
    assert not shares_a_name(["THE STRANGER", "THE DUKE"])  # "THE" is not a name


def test_the_header_capitals_fix_changes_only_the_label(tmp_path):
    from canon.doctor import fix_label, format_findings

    text = "Scene heading: INT. HALL - NIGHT\nSCENE HEADING: INT. HALL - DAY\nSCENE HEADING is said aloud\n"
    fixed, count = fix_label(text, "Scene heading", "SCENE HEADING", "Scene heading")
    assert count == 1
    assert fixed == "Scene heading: INT. HALL - NIGHT\nScene heading: INT. HALL - DAY\nSCENE HEADING is said aloud\n"

    for n, label in ((1, "Scene heading"), (2, "Scene heading"), (3, "SCENE HEADING")):
        (tmp_path / f"episode-00{n}-x.txt").write_text(
            f"EPISODE NUMBER: Episode {n}\nSCENE 01\n{label}: INT. HALL - NIGHT\n", encoding="utf-8"
        )
    (finding,) = format_findings(str(tmp_path))
    assert finding.edit.at == "E03.format.Scene heading"
    assert (finding.edit.old, finding.edit.new) == ("SCENE HEADING", "Scene heading")


def _place_finding(fid, where, found, hint="", edit=None):
    return Finding(
        id=fid, detector="joins", severity="visible", source="check", ep=4, scene=1,
        start="00:00.00", where=where, found=found,
        suggestion=f"heading CONTINUOUS: the same moment is two buildings. If it is one building, use one name. {hint}".strip(),
        context="INT. CATHEDRAL AISLE – CONTINUOUS | INT. CHAPEL – CONTINUOUS",
        group="building", edit=edit,
    )


HINT = (
    "Canon suggests cathedral: the show's scene headings say cathedral 20 times and chapel 2 times. "
    "If it is one building, change E04 S01's heading to cathedral."
)


def test_a_place_card_with_a_clear_majority_offers_the_heading_fix():
    from canon.issues import _card_key, _place_card

    edit = Edit(at="E04.S01.heading", old="chapel", new="cathedral")
    before = _place_finding("F0237", "E03 S03 -> E04 S01", "cathedral -> chapel", HINT, edit)
    after = _place_finding("F0238", "E04 S01 -> E05 S01", "chapel -> cathedral", HINT, edit)
    assert _card_key(before) == _card_key(after)          # one odd heading, one card

    place = _place_card(_card_key(before), [before, after])

    assert place.lane == "ready"                           # code-proven; a person still presses Fix
    assert place.how_found == "Rule"
    assert place.fixable == ("F0237", "F0238")
    assert place.title == "E04 S01: chapel → cathedral"
    assert place.sentence == (
        "E04 S01 calls the building a chapel, but the same moment is a cathedral on both sides "
        "of it. Fix: E04 S01 → cathedral."
    )
    assert place.why == HINT
    assert not any(term in (place.why + place.sentence + place.problem).lower() for term in BANNED)


def test_a_place_card_without_a_fix_stays_by_hand():
    from canon.issues import _card_key, _place_card

    finding = _place_finding("F0248", "E28 S01 -> E29 S01", "manor -> castle")
    place = _place_card(_card_key(finding), [finding])

    assert place.lane == "hand"
    assert place.fixable == ()
    assert place.title == "manor or castle?"
    assert place.why == (
        "Read the two scenes. If it is one building, use the same name in both headings. "
        "If the characters really go somewhere else, choose 'Not a problem'."
    )


def test_the_reason_never_overstates_the_choice():
    from canon.issues import _choice_why

    close = _choice_why("Ashburton", {"Ashburton": 10, "Ashburn": 9}, "times", "ai", "name")
    clear = _choice_why("Clarissa", {"Clarissa": 74, "Clarisse": 1}, "times", "ai", "name")
    # 19 against 13 is a clear lead, not "almost equal".
    lead = _choice_why("Ashbury", {"Ashbury": 19, "Ashbourne": 13, "Ashburn": 9}, "times", "ai", "name")
    assert "almost equally" not in lead and "'Ashbury' is used most (19 of 41 times)" in lead
    code = _choice_why("Thorne", {"Thorne": 4, "Thorn": 1}, "times", "code", "name")

    # A near tie is never given as a reason: the person picks.
    assert close == (
        "The AI checked that these are one name. 'Ashburton' (10) and 'Ashburn' (9) are used "
        "almost equally, so pick the right one in Details."
    )
    assert clear == (
        "The AI checked that these are one name. 'Clarissa' is used most (74 of 75 times), so "
        "Canon suggests it. You can pick another in Details."
    )
    # Without the AI, the card must not claim the AI checked anything.
    assert code.startswith("Canon's code thinks these are one name; no AI checked it.")
    assert _choice_why("X", {}, "times", "ai", "name") == (
        "The AI checked that these are one name. Canon suggests 'X'. You can pick another in Details."
    )


def test_how_to_decide_matches_what_the_place_card_offers():
    from canon.issues import _card_key, _place_card

    edit = Edit(at="E04.S01.heading", old="chapel", new="cathedral")
    with_fix = _place_card("place:x", [_place_finding("F1", "E03 S03 -> E04 S01", "cathedral -> chapel", HINT, edit)])
    by_hand = _place_card("place:y", [_place_finding("F2", "E28 S01 -> E29 S01", "manor -> castle")])

    assert canon_app.how_to_decide(with_fix) == (
        "If it is one building, press Fix to use one name. "
        "If the characters really go into another building, it is not a mistake: leave it."
    )
    assert canon_app.how_to_decide(by_hand) == (
        "If it is one building, use the same name in both headings. "
        "If the characters really go into another building, choose 'Not a problem'."
    )
    # "Not a problem" must be a real choice on a by-hand card.
    assert "Not a problem" in canon_app.HAND_OPTIONS


def test_doubtful_time_cards_stay_for_a_person(recorded):
    # The place changes at this cut, so time may have passed: never Ready.
    time = card(build_cards(recorded), "time:E02.S01.time|DAY|NIGHT")
    assert time.lane == "check"
    assert time.how_found == "You decide"


def test_details_list_each_change_once():
    from canon.issues import _card_key, _time_card

    findings = [
        _flip("F0126", "E22 S04 -> E23 S01", "DAY (CONTINUOUS) -> NIGHT (NIGHT)"),
        _flip("F0127", "E23 S01 -> E24 S01", "NIGHT (NIGHT) -> DAY (DAY)"),
    ]
    time = _time_card(_card_key(findings[0]), findings)
    groups = canon_app.change_groups(time)

    # Two cuts, one heading to change: one row, one tick box, both cuts fixed together.
    assert [[f.id for f in g] for g in groups] == [["F0126", "F0127"]]
    label = canon_app.change_label(groups[0])
    assert label.endswith("same fix for 2 cuts")
    assert "(cut " not in label
