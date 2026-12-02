from pathlib import Path

import pytest

from canon.joins import CONTINUOUS_NOTES, TIME_SKIP, find_joins, place_carries_over, place_words
from canon.models import Beat, Episode, Scene, Show
from canon.parse import parse_show

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "ravenscar"


@pytest.fixture(scope="module")
def findings():
    return find_joins(parse_show(SAMPLE))


def test_time_flip_on_a_continuous_episode_join(findings):
    time = [f for f in findings if f.group == "time"]

    assert [f.where for f in time] == ["E01 S02 -> E02 S01"]
    # The cabin, then the hall gates: the place changes, so time may have passed. Still
    # flagged, but as a check a person decides, never a one-click rule fix.
    assert time[0].source == "check"
    assert time[0].found.startswith("NIGHT")
    assert "-> DAY" in time[0].found
    assert 'notes say "Picks up immediately"' in time[0].suggestion
    assert "The place changes across the cut" in time[0].suggestion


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

from canon.joins import Join, place_fix, place_hint  # noqa: E402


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


# ---- a day/night flip is a rule only when the place carries over ----

@pytest.mark.parametrize(
    "a, b, same",
    [
        ("WOODLAND COTTAGE", "COTTAGE GROUNDS", True),
        ("RAVENSCAR MANOR - WEST WING BEDCHAMBER", "LADY MARGARET'S BEDCHAMBER", True),
        ("CASTLE DUNGEON CELL", "CASTLE CORRIDOR", False),        # two rooms of one castle
        ("RAVENSCAR MANOR - LIBRARY", "RAVENSCAR MANOR - STUDY", False),
        ("CATHEDRAL STEPS", "WOODLAND PATH", False),
        ("GREAT HALL / VESTIBULE", "MARGARET'S CHAMBERS", False),
    ],
)
def test_place_carries_over_only_on_a_shared_room_word(a, b, same):
    assert place_carries_over(Scene(ep=1, num=1, heading="", start=0, end=1, place=a),
                              Scene(ep=1, num=2, heading="", start=1, end=2, place=b)) is same
    assert "manor" not in place_words(a) and "castle" not in place_words(a)


def _show(place_a, place_b, notes):
    def scene(ep, place, time):
        return Scene(ep=ep, num=1, heading=f"INT. {place} – {time}", start=0, end=10, place=place, time=time)

    def shot(ep):
        return Beat(id=f"E{ep:02d}.S01.B01", ep=ep, scene=1, kind="shot", start=0, end=10, text="A room.")

    return Show(
        title="t",
        episodes=[
            Episode(num=1, scenes=[scene(1, place_a, "NIGHT")], beats=[shot(1)]),
            Episode(num=2, continuity=notes, scenes=[scene(2, place_b, "DAY")], beats=[shot(2)]),
        ],
    )


def test_a_flip_in_one_room_is_a_rule():
    flips = [f for f in find_joins(_show("TIMBER CABIN", "TIMBER CABIN", "Picks up immediately from Episode 1.")) if f.group == "time"]
    assert [f.source for f in flips] == ["rule"]
    assert "One of these headings is wrong." in flips[0].suggestion


def test_a_flip_whose_notes_name_the_light_is_a_check():
    notes = "Picks up immediately, continuing the quiet evening in the cabin."
    flips = [f for f in find_joins(_show("TIMBER CABIN", "TIMBER CABIN", notes)) if f.group == "time"]
    assert [f.source for f in flips] == ["check"]
    assert '("evening")' in flips[0].suggestion
    assert flips[0].edit is not None          # the person can still apply the fix


def test_a_clear_majority_comes_with_the_heading_fix():
    hint, edit = place_fix(_join("CATHEDRAL AISLE", "CHAPEL"), "cathedral", "chapel", Counter(cathedral=20, chapel=2))

    assert hint.startswith("Canon suggests cathedral")
    assert (edit.at, edit.old, edit.new) == ("E04.S01.heading", "chapel", "cathedral")


def test_no_fix_when_the_word_is_twice_in_the_heading():
    # Which "chapel" to change is not clear, so the card says what to do but fixes nothing.
    hint, edit = place_fix(_join("CATHEDRAL AISLE", "CHAPEL OF THE OLD CHAPEL"), "cathedral", "chapel",
                           Counter(cathedral=20, chapel=2))

    assert hint.startswith("Canon suggests cathedral")
    assert edit is None


# ---- the reason a place card stays by hand ----

def test_both_names_in_use_is_the_writers_call():
    text, edit = place_fix(_join("DUCHESS'S BEDCHAMBER", "CASTLE DUNGEON STAIRWELL"), "manor", "castle",
                           Counter(manor=16, castle=6), before_from="earlier")
    assert edit is None
    assert text == (
        "Why by hand: the show uses both names (manor in 16 headings, castle in 6 headings), "
        "so Canon can't pick one. The writer decides which it is."
    )


def test_a_name_only_in_a_description_needs_a_person_to_read_the_scene():
    text, edit = place_fix(_join("WOODEN OUTPOST / SNOWY PATH", "CATHEDRAL STEPS"), "chapel", "cathedral",
                           Counter(cathedral=20, chapel=2), before_from="description")
    assert edit is None
    assert text == (
        "Why by hand: headings call it a cathedral (20 times), but E03 S03's description calls it "
        "a chapel. One word can't fix that, so read the scene. If it is a different building, leave it."
    )


def test_too_few_scenes_to_tell():
    text, edit = place_fix(_join("ST. ALBAN'S CATHEDRAL", "ST. ALBAN'S CHAPEL"), "cathedral", "chapel",
                           Counter(cathedral=1, chapel=1))
    assert edit is None
    assert text == (
        "Why by hand: too few scenes name this place to pick one (cathedral in 1 heading, chapel in "
        "1 heading). Pick one and edit the heading."
    )
