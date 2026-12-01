from pathlib import Path

import pytest

from canon import judge, llm
from canon.mentions import build_index
from canon.names import build_candidates
from canon.parse import parse_show
from canon.pipeline import run
from canon.speakers import speaker_stats

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "ravenscar"
RAVENS = frozenset({"Ravenscar", "Ravenscourt", "Ravensgar"})
THORNE = frozenset({"Thorne", "Thorn", "Thomson"})
MARGARET = frozenset({"Margaret", "Margarett"})


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """The full pipeline on the sample, replaying the live answers in samples/recorded."""
    return run(str(SAMPLE), str(tmp_path_factory.mktemp("sample")), model="fake/recorded")


@pytest.fixture(scope="module")
def sample():
    show = parse_show(SAMPLE)
    index = build_index(show)
    return show, index, speaker_stats(show, index), judge.co_speaking_scenes(show)


def test_the_judges_find_exactly_the_planted_names(recorded):
    names = {frozenset(g.spellings): g for g in recorded["name_groups"]}

    assert set(names) == {RAVENS, THORNE, MARGARET}
    assert names[RAVENS].canonical == "Ravenscar"
    assert names[THORNE].canonical == "Thorne"
    assert names[MARGARET].canonical == "Margaret"
    assert all(g.source == "ai" for g in names.values())
    assert any(set(a["spellings"]) <= {"Hartwell", "Hartley"} for a in recorded["apart"])


def test_the_judges_find_exactly_the_planted_speakers(recorded):
    speakers = {frozenset(g.labels): g for g in recorded["speaker_groups"]}

    assert set(speakers) == {frozenset({"EDMUND", "LORD EDMUND"}), frozenset({"HOODED FIGURE", "MARGARET"})}
    assert speakers[frozenset({"HOODED FIGURE", "MARGARET"})].intentional


def test_the_spelling_judge_keeps_only_typos(recorded):
    verdicts = {v["word"]: v for v in recorded["verdicts"]}
    typos = {f.found: f.suggestion for f in recorded["findings"] if f.detector == "spelling"}

    assert typos == {"seizzure": "seizure", "gentelman": "gentleman"}
    assert verdicts["gaol"]["verdict"] == "valid"
    assert "thee" not in verdicts or verdicts["thee"]["verdict"] == "valid"


def test_every_finding_says_how_it_was_found(recorded):
    assert recorded["findings"]
    assert all(f.source in {"rule", "ai", "check"} for f in recorded["findings"])
    assert recorded["manifest"]["complete"] is True


def test_the_veto_splits_labels_that_speak_in_one_scene(sample):
    _, _, stats, co = sample

    components, vetoed = judge.apply_veto(["GUARD", "ROYAL GUARD"], stats, co)

    assert sorted(map(sorted, components)) == [["GUARD"], ["ROYAL GUARD"]]
    assert vetoed and vetoed[0][2].startswith("E02 S01")


def test_a_confident_merge_the_veto_breaks_becomes_a_check(sample):
    _, _, stats, co = sample

    groups, checks = judge._speaker_groups(
        [(["STRANGER", "EDMUND"], "EDMUND", False, "high", "same man", "ai")], stats, co
    )

    assert groups == []
    assert [(c.source, c.where) for c in checks] == [("check", "STRANGER")]
    assert "E04 S01" in checks[0].found


def test_an_unsure_merge_is_a_check_not_a_group(sample):
    _, _, stats, co = sample

    groups, checks = judge._speaker_groups(
        [(["STRANGER", "ROYAL GUARD"], "STRANGER", False, "low", "both serve the Crown", "ai")],
        stats,
        co,
    )

    assert groups == []
    assert len(checks) == 1 and checks[0].source == "check"


def test_a_bad_answer_is_retried_once_then_the_run_fails(monkeypatch):
    calls = []
    bad = judge.NamesOut(groups=[{"spellings": ["Ravenscar", "Ravenswood"], "same_entity": True, "canonical": "Ravenscar"}])

    def fake_generate(stage, prompt, schema, **kwargs):
        calls.append(prompt)
        return bad

    monkeypatch.setattr(judge.llm, "generate", fake_generate)
    spec = judge.ModelSpec(routes=["deepseek/deepseek-flash"])

    with pytest.raises(llm.LLMFailed):
        judge.ask("names", "PROMPT", judge.NamesOut, spec, judge._check_names(["Ravenscar"]))

    assert len(calls) == 2
    assert '"Ravenswood" is not one of the spellings given' in calls[1]


def test_a_corrected_second_answer_is_accepted(monkeypatch):
    answers = [
        judge.NamesOut(groups=[{"spellings": ["ravenscar"], "same_entity": False}]),
        judge.NamesOut(groups=[{"spellings": ["Ravenscar", "Ravensgar"], "same_entity": True, "canonical": "Ravenscar"}]),
    ]
    monkeypatch.setattr(judge.llm, "generate", lambda *a, **k: answers.pop(0))
    spec = judge.ModelSpec(routes=["deepseek/deepseek-flash"])

    out = judge.ask("names", "PROMPT", judge.NamesOut, spec, judge._check_names(["Ravenscar", "Ravensgar"]))

    assert out.groups[0].spellings == ["Ravenscar", "Ravensgar"]


def test_a_bad_key_is_not_hidden_by_the_majority_rule(sample, monkeypatch):
    show, index, _, _ = sample
    candidates, _ = build_candidates(index)

    def bad_key(*args, **kwargs):
        raise llm.LLMFailed(
            "DeepSeek rejected the API key (HTTP 401).",
            kind="auth",
            hint="Paste a valid DeepSeek key in the sidebar.",
        )

    monkeypatch.setattr(judge.llm, "generate", bad_key)
    spec = judge.ModelSpec(routes=["deepseek/deepseek-flash"])

    with pytest.raises(llm.LLMFailed) as error:
        judge.judge_names(candidates[:1], index, show, spec)

    assert error.value.kind == "auth"
    assert "rejected the API key" in str(error.value)
    assert "0 of 3" not in str(error.value)


def test_the_majority_error_keeps_the_underlying_reason(sample, monkeypatch):
    show, index, _, _ = sample
    candidates, _ = build_candidates(index)

    def bad_json(*args, **kwargs):
        raise llm.LLMFailed(
            "DeepSeek did not return usable JSON.",
            kind="response",
            detail="deepseek/deepseek-flash returned invalid JSON 4 times",
        )

    monkeypatch.setattr(judge.llm, "generate", bad_json)
    spec = judge.ModelSpec(routes=["deepseek/deepseek-flash"])

    with pytest.raises(llm.LLMFailed) as error:
        judge.judge_names(candidates[:1], index, show, spec)

    assert "0 of 3" in str(error.value)
    assert "did not return usable JSON" in str(error.value)
    assert "invalid JSON" in error.value.detail


def test_code_only_mode(sample):
    show, index, stats, _ = sample
    candidates, _ = build_candidates(index)

    names = {frozenset(g.spellings): g for g in judge.code_names(candidates, index)}
    speakers, _ = judge.code_speakers(stats, show)

    assert names[MARGARET].canonical == "Margaret"           # most mentions, not most spoken
    assert all(g.source == "code" for g in names.values())
    assert [sorted(g.labels) for g in speakers] == [["EDMUND", "LORD EDMUND"]]


def _try(*groups):
    return judge.NamesOut(
        groups=[
            {"spellings": list(g), "same_entity": len(g) > 1, "canonical": g[0], "confidence": "high"}
            for g in groups
        ]
    )


def test_majority_vote_groups_what_most_tries_agree_on():
    spellings = ["Ravenscar", "Ravenscourt", "Ravensgar", "Hartwell"]
    tries = [
        _try(("Ravenscar", "Ravenscourt"), ("Ravensgar",), ("Hartwell",)),          # splits one spelling off
        _try(("Ravenscar", "Ravenscourt", "Ravensgar"), ("Hartwell",)),
        _try(("Ravenscar", "Ravenscourt", "Ravensgar"), ("Hartwell",)),
    ]

    out = judge.majority(tries, spellings)
    together = [g for g in out.groups if g.same_entity]

    assert [sorted(g.spellings) for g in together] == [["Ravenscar", "Ravenscourt", "Ravensgar"]]
    assert together[0].confidence == "medium"                 # only 2 of 3 made exactly this group
    assert "2 of 3 tries" in together[0].reason
    assert any(g.spellings == ["Hartwell"] and not g.same_entity for g in out.groups)


def test_a_group_every_try_agrees_on_keeps_its_confidence():
    tries = [_try(("Thorne", "Thorn"),) for _ in range(3)]

    out = judge.majority(tries, ["Thorne", "Thorn"])

    assert out.groups[0].confidence == "high" and out.groups[0].canonical == "Thorne"


# ---- the veto also guards unsure merges (failure 3) ----

def test_an_unsure_merge_of_co_speaking_labels_asks_nobody(sample):
    _, _, stats, co = sample

    # GUARD and ROYAL GUARD speak in E2 S1: code knows they are two people, so a person is
    # never asked whether they are one.
    groups, checks = judge._speaker_groups(
        [(["GUARD", "ROYAL GUARD"], "GUARD", False, "low", "both guard the gate", "ai")], stats, co
    )

    assert groups == [] and checks == []


def test_an_unsure_merge_keeps_only_the_part_the_veto_allows(sample):
    _, _, stats, co = sample

    groups, checks = judge._speaker_groups(
        [(["GUARD", "ROYAL GUARD", "STRANGER"], "GUARD", False, "low", "all serve the Crown", "ai")],
        stats,
        co,
    )

    assert groups == []
    assert [c.where for c in checks] == ["GUARD / STRANGER"] or [c.where for c in checks] == ["ROYAL GUARD / STRANGER"]
    assert not any("GUARD / ROYAL GUARD" in c.where for c in checks)


# ---- who a role label is, episode by episode ----

def test_role_labels_are_the_labels_without_a_name(sample):
    _, _, stats, _ = sample

    assert judge.role_labels(stats) == ["GUARD", "HOODED FIGURE", "ROYAL GUARD", "STRANGER"]


def test_the_identity_prompt_gives_the_story_around_each_episode(sample):
    show, index, stats, _ = sample

    prompt, asked = judge.identity_prompt("STRANGER", stats, show, index)

    assert asked == [1, 4]
    assert '"EDMUND"' in prompt and '"STRANGER": ' not in prompt     # never offered itself
    assert "Episode 1" in prompt and "Episode 4" in prompt
    assert "Next episode's summary:" in prompt
    assert "Named on screen while it speaks: Edmund" in prompt


def test_an_identity_answer_must_name_a_real_label():
    check = judge._check_identity("MAID", ["EDMUND", "MARGARET"], [1, 4])

    good = judge.IdentityOut(episodes=[{"episode": 1, "label": "edmund"}, {"episode": 4, "label": "NONE"}])
    bad = judge.IdentityOut(episodes=[{"episode": 2, "label": "Margret"}, {"episode": 1, "label": "MAID"}])

    assert check(good) == []
    problems = check(bad)
    assert any("episode 2" in p for p in problems)
    assert any('"Margret"' in p for p in problems)
    assert any("role label itself" in p for p in problems)


def _verdict(label, ep, target, confidence="high", reason="the camera names him"):
    return {"label": label, "episode": ep, "is": target, "confidence": confidence, "reason": reason}


def test_a_role_label_that_is_a_named_character_is_relabelled_in_that_episode_only(sample):
    show, _, stats, _ = sample
    verdicts = {"STRANGER": [_verdict("STRANGER", 1, "EDMUND"), _verdict("STRANGER", 4, "NONE", "low")]}

    findings, drop, log = judge.identity_findings(verdicts, stats, show, [])

    assert findings and all(f.source == "check" and f.ep == 1 for f in findings)
    assert {(f.found, f.suggestion) for f in findings} == {("STRANGER", "EDMUND")}
    assert all(f.edit and f.edit.at.endswith(".label") and f.edit.new == "EDMUND" for f in findings)
    assert {f.group for f in findings} == {"who:STRANGER>EDMUND"}
    assert drop == set()
    assert log == ["STRANGER E4: NONE (low), not used"]


def test_a_role_label_that_is_two_people_raises_one_check(sample):
    show, _, stats, _ = sample
    verdicts = {"STRANGER": [_verdict("STRANGER", 1, "EDMUND"), _verdict("STRANGER", 4, "NONE", "medium")]}

    findings, _, _ = judge.identity_findings(verdicts, stats, show, [])

    two = [f for f in findings if f.group == "two:STRANGER"]
    assert len(two) == 1
    assert two[0].found == "STRANGER may be two people: EDMUND in E1; another person in E4"


def test_the_veto_overrules_an_identity_answer_per_episode(sample):
    show, _, stats, _ = sample
    # E4: STRANGER speaks in one scene with EDMUND, so it cannot be Edmund there.
    verdicts = {"STRANGER": [_verdict("STRANGER", 4, "EDMUND")]}

    findings, _, log = judge.identity_findings(verdicts, stats, show, [])

    assert findings == []
    assert log == ["STRANGER E4: EDMUND vetoed, they speak in one scene"]


def test_an_identity_answer_that_contradicts_a_group_drops_that_episode_from_the_group(sample):
    show, _, stats, _ = sample
    group = judge.SpeakerGroup(
        id="S009", labels=["STRANGER", "LORD EDMUND"], canonical="LORD EDMUND", confidence="high", source="ai"
    )
    # The group says STRANGER is Lord Edmund for the whole show; the story says E1's stranger
    # is a different label (a stand-in here: MARGARET never speaks with STRANGER in E1).
    verdicts = {"STRANGER": [_verdict("STRANGER", 1, "MARGARET"), _verdict("STRANGER", 4, "LORD EDMUND")]}

    findings, drop, _ = judge.identity_findings(verdicts, stats, show, [group])

    e1 = {b.id for e in show.episodes for b in e.beats if b.speaker == "STRANGER" and b.ep == 1}
    assert drop == {(beat, "S009") for beat in e1}
    assert {f.suggestion for f in findings if f.group.startswith("who:")} == {"MARGARET"}
    assert any(f.group == "two:STRANGER" for f in findings)


def test_a_disguise_keeps_its_label(sample):
    show, _, stats, _ = sample
    group = judge.SpeakerGroup(
        id="S001", labels=["HOODED FIGURE", "MARGARET"], canonical="MARGARET",
        intentional=True, confidence="high", source="ai",
    )
    verdicts = {"HOODED FIGURE": [_verdict("HOODED FIGURE", 1, "MARGARET"), _verdict("HOODED FIGURE", 2, "MARGARET")]}

    findings, drop, log = judge.identity_findings(verdicts, stats, show, [group])

    assert findings == [] and drop == set() and log == []


def test_role_sentences_find_the_role_word_next_to_a_name(sample):
    show, _, _, _ = sample

    found = judge.role_sentences("HOODED FIGURE", show, {"Margaret", "Edmund"})

    assert any(ep == 3 and "Margaret" in sentence for ep, sentence in found)
    assert all(not sentence.startswith("HOODED FIGURE:") for _, sentence in found)   # never its own lines


def test_a_title_is_not_a_role_word(sample):
    show, _, _, _ = sample

    # "Lord" stands before every lord's name, so it says nothing about who LORD is.
    assert judge.role_sentences("LORD", show, {"Margaret", "Edmund"}) == []


def _who_try(answers):
    return {ep: {"label": "MAID", "episode": ep, "is": who, "confidence": conf, "reason": f"{who} clue"}
            for ep, (who, conf) in answers.items()}


def test_an_identity_verdict_needs_a_majority_of_tries():
    tries = [
        _who_try({3: ("MARGARET", "high"), 9: ("NONE", "high")}),
        _who_try({3: ("MARGARET", "medium"), 9: ("EDMUND", "high")}),
        _who_try({3: ("NONE", "high"), 9: ("MARGARET", "low")}),
    ]

    verdicts = {v["episode"]: v for v in judge.identity_majority("MAID", tries, [3, 9])}

    assert verdicts[3]["is"] == "MARGARET" and verdicts[3]["confidence"] == "medium"   # lowest of the 2
    assert verdicts[3]["votes"] == "2 of 3"
    assert verdicts[9]["is"] is None and verdicts[9]["confidence"] == "low"           # a 3-way split


def test_a_failed_try_still_counts_against_the_majority():
    # Two of three tries failed: one answer is not a majority of three.
    verdicts = judge.identity_majority("MAID", [_who_try({3: ("MARGARET", "high")})], [3])

    assert verdicts[0]["is"] is None


def test_one_person_unsure_in_one_episode_is_not_two_people(sample):
    show, _, stats, _ = sample
    verdicts = {"STRANGER": [_verdict("STRANGER", 1, "MARGARET", "low"), _verdict("STRANGER", 4, "MARGARET", "low")]}

    findings, _, _ = judge.identity_findings(verdicts, stats, show, [])

    assert not any(f.group.startswith("two:") for f in findings)
def test_an_ai_disguise_that_is_only_a_title_becomes_a_rename():
    from canon.findings import speaker_rows
    from canon.judge import _CharacterOut, _speaker_groups, co_speaking_scenes, merge_overlaps
    from canon.mentions import build_index
    from canon.parse import parse_show
    from canon.speakers import speaker_stats

    show = parse_show("samples/ravenscar")
    stats = speaker_stats(show, build_index(show))
    answer = [
        _CharacterOut(labels=["EDMUND", "LORD EDMUND"], canonical="EDMUND", intentional=True,
                      confidence="medium", reason="a title added to his name"),
        _CharacterOut(labels=["HOODED FIGURE", "MARGARET"], canonical="MARGARET", intentional=True,
                      confidence="high", reason="unmasked as Margaret"),
    ]
    groups, _ = _speaker_groups(merge_overlaps(answer), stats, co_speaking_scenes(show))
    by_labels = {tuple(g.labels): g for g in groups}

    edmund = by_labels[("EDMUND", "LORD EDMUND")]
    assert not edmund.intentional
    assert sum(1 for row in speaker_rows([edmund], show) if row.edit) == 3
    hooded = by_labels[("HOODED FIGURE", "MARGARET")]
    assert hooded.intentional
    assert not any(row.edit for row in speaker_rows([hooded], show))


def test_once_two_name_tries_agree_the_third_cannot_change_the_vote():
    from canon.judge import NAME_TRIES, NamesOut, _NameGroupOut, _agreed_names, majority

    spellings = ["Ashbury", "Ashburg", "Ashbourne"]
    split = NamesOut(groups=[
        _NameGroupOut(spellings=["Ashbury", "Ashburg"], same_entity=True, canonical="Ashbury", confidence="high", reason="a"),
        _NameGroupOut(spellings=["Ashbourne"], same_entity=False, reason="b"),
    ])
    merged = NamesOut(groups=[
        _NameGroupOut(spellings=spellings, same_entity=True, canonical="Ashbury", confidence="high", reason="c"),
    ])
    # Two tries agree: every try for that name is no longer needed.
    assert _agreed_names({("N1", 1): (split, None), ("N1", 2): (split, None)}) == {
        ("N1", a) for a in range(1, NAME_TRIES + 1)
    }
    # Two tries disagree: wait for the third.
    assert _agreed_names({("N1", 1): (split, None), ("N1", 2): (merged, None)}) == set()

    def grouping(out):
        return sorted(sorted(g.spellings) for g in out.groups if g.same_entity and len(g.spellings) >= 2)

    # Whatever the third try says, the vote equals the two agreeing tries.
    for third in (split, merged):
        assert grouping(majority([split, split, third], spellings)) == grouping(majority([split, split], spellings))
