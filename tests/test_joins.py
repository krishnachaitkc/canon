from pathlib import Path

import pytest

from canon.joins import CONTINUOUS_NOTES, TIME_SKIP, find_joins
from canon.parse import parse_show

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "ravenscar"


@pytest.fixture(scope="module")
def findings():
    return find_joins(parse_show(SAMPLE))


def test_time_flip_on_a_continuous_episode_join(findings):
    time = [f for f in findings if f.group == "time"]

    assert [f.where for f in time] == ["E01 S02 -> E02 S01"]
    assert time[0].source == "rule"
    assert time[0].found.startswith("NIGHT")
    assert "-> DAY" in time[0].found
    assert 'notes say "Picks up immediately"' in time[0].suggestion


def test_the_next_morning_is_not_continuous(findings):
    assert not any(f.where.startswith("E02 S03 -> E03") for f in findings)


def test_a_new_scene_at_night_is_not_a_flip(findings):
    # E2 S1 is DAY and S2 is NIGHT, but S2 is a new scene, not CONTINUOUS.
    assert not any(f.where == "E02 S01 -> E02 S02" for f in findings)


def test_one_building_with_two_names_is_a_check(findings):
    building = {f.where: f for f in findings if f.group == "building"}

    assert sorted(building) == ["E01 S01 -> E01 S02", "E03 S02 -> E04 S01"]
    assert building["E03 S02 -> E04 S01"].found == "cathedral -> chapel"
    assert building["E01 S01 -> E01 S02"].found == "cottage -> cabin"   # from the descriptions
    assert all(f.source == "check" for f in building.values())


def test_rooms_of_one_building_are_not_flagged(findings):
    assert not any(f.where == "E02 S02 -> E02 S03" for f in findings)


@pytest.mark.parametrize(
    "notes, continuous",
    [
        ("Picks up immediately from Episode 1's cliffhanger.", True),
        ("Follows directly from Episode 2's confrontation.", True),
        ("Directly follows Episode 47's public disgrace.", True),
        ("Picks up right after Edmund commands his men.", True),
        ("Picks up immediately following Margaret's ordeal.", True),
        ("Episode 34 transitions directly into the courtroom trial.", False),
        ("Follows directly on from Episode 2, the next morning.", False),
        ("Picks up the morning after Episode 16.", False),
        ("Following her encounter with Edmund in the forest.", False),
    ],
)
def test_which_notes_mean_real_time(notes, continuous):
    assert (bool(CONTINUOUS_NOTES.search(notes)) and not TIME_SKIP.search(notes)) == continuous


# ---- the show-wide majority suggestion on a place card ----

from collections import Counter  # noqa: E402

from canon.joins import Join, place_hint  # noqa: E402
from canon.models import Scene  # noqa: E402


def _scene(ep, num, place, time="CONTINUOUS"):
    return Scene(ep=ep, num=num, heading=f"INT. {place} – {time}", start=0, end=1, place=place, time=time)


def _join(prev_place, next_place):
    return Join(_scene(3, 3, prev_place, "DAY"), _scene(4, 1, next_place), True, "heading CONTINUOUS")


def test_the_odd_heading_gets_the_shows_usual_name():
    hint = place_hint(_join("CATHEDRAL AISLE", "CHAPEL"), "cathedral", "chapel", Counter(cathedral=20, chapel=2))

    assert hint == (
        "Canon suggests cathedral: the show's scene headings say cathedral 20 times and chapel 2 times. "
        "If it is one building, change E04 S01's heading to cathedral."
    )


def test_the_odd_heading_can_be_before_the_cut():
    hint = place_hint(_join("CHAPEL", "CATHEDRAL STEPS"), "chapel", "cathedral", Counter(cathedral=20, chapel=1))

    assert "chapel 1 time." in hint
    assert hint.endswith("change E03 S03's heading to cathedral.")


@pytest.mark.parametrize(
    "heads",
    [
        Counter(manor=16, castle=6),      # under 3 times as often: too close to call
        Counter(cathedral=1, chapel=1),   # no evidence either way
        Counter(cathedral=4, chapel=1),   # too few headings to trust
    ],
)
def test_no_suggestion_without_a_clear_majority(heads):
    usual, odd = heads.most_common(2)[0][0], heads.most_common(2)[1][0]
    assert place_hint(_join(usual.upper(), odd.upper()), usual, odd, heads) == ""


def test_a_name_from_the_descriptions_is_never_corrected():
    # The street scene only mentions a church spire; its heading names no building.
    hint = place_hint(_join("COBBLESTONE STREET", "CATHEDRAL ENTRANCE"), "church", "cathedral", Counter(cathedral=20))

    assert hint == ""
