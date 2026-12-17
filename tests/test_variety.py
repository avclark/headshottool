"""Looks, hands, and variety selection on made-up records."""

import numpy as np
import pytest

from headshots.cli import parse_args
from headshots.config import ConfigError, load_config
from headshots.hands import gesture
from headshots.looks import Looks, LookSpace, similarity
from headshots.output import _slug, count_looks, grouped_sheet
from headshots.quality import reject
from headshots.refine import Candidate
from headshots.scoring import find_neutral, score
from headshots.variety import build_pool, candidate_moments, spread


@pytest.fixture
def person(clean):
    """Resting face throughout: a slight smile, eyes on the camera."""
    clean.blendshapes[:] = 0.02
    clean.blendshapes[::2] += 0.03  # so that no channel counts as dead
    for side in ("Left", "Right"):
        clean.shape(f"eyeBlink{side}")[:] = 0.2
        clean.shape(f"mouthSmile{side}")[:] = 0.2
    clean.roll[:] = 0
    return clean


@pytest.fixture
def describe(person, cfg):
    """Looks of the person after changing frame 10."""

    def run(yaw=0.0, pitch=0.0, roll=0.0, **shapes):
        neutral = find_neutral(person, np.ones(len(person), bool), cfg.scoring)
        neutral.live[:] = True
        space = LookSpace.build(person, np.ones(len(person), bool), neutral, 0.345, cfg.looks)
        person.yaw[10], person.pitch[10], person.roll[10] = yaw, pitch, roll
        for name, value in shapes.items():
            for full in (name, f"{name}Left", f"{name}Right"):
                if full in person.blendshape_names:
                    person.shape(full)[10] = value
        return space.describe(person).only(10)

    return run


@pytest.mark.parametrize(
    ("shapes", "name"),
    [
        ({}, "calm"),
        ({"mouthSmile": 0.7}, "calm smile"),
        ({"mouthSmile": 0.9, "mouthUpperUp": 0.4}, "big smile"),
        ({"mouthSmile": 0.9, "mouthUpperUp": 0.4, "jawOpen": 0.5}, "laughing"),
        ({"browInnerUp": 0.8, "browOuterUp": 0.8}, "raised brows"),
        ({"browInnerUp": 0.8, "browOuterUp": 0.8, "jawOpen": 0.5}, "surprised"),
        ({"browOuterUpLeft": 0.6}, "skeptical"),
        ({"mouthPress": 0.6}, "pressed lips"),
        ({"mouthSmile": 0.0, "browDown": 0.3}, "serious"),
        ({"browDown": 0.7}, "stern"),
    ],
)
def test_expression_names(describe, shapes, name):
    assert describe(**shapes).expression == [name]


def test_looking_away_or_a_resting_hand_makes_a_calm_face_thoughtful(describe):
    calm = describe()
    assert calm.title(0) == "calm"
    assert calm.with_hand("hand on chin").title(0) == "thoughtful, hand on chin"
    assert describe(eyeLookOutLeft=0.8, eyeLookInRight=0.8).title(0) == "thoughtful, looking aside"


def test_turned_head_is_not_a_look_of_its_own_when_the_eyes_are_aside_too(describe):
    look = describe(yaw=20, eyeLookOutLeft=0.8, eyeLookInRight=0.8)
    assert (look.head_name, look.gaze_name) == (["head turned"], ["to the side"])
    assert look.title(0) == "thoughtful, looking aside"


def test_gaze_names(describe):
    assert describe().gaze_name == ["to camera"]
    assert describe(eyeLookDown=0.6).gaze_name == ["down"]
    assert describe(eyeLookDown=0.0, eyeLookUp=0.6).gaze_name == ["up"]


def test_turned_head_with_eyes_held_on_the_camera_is_still_to_camera(describe, cfg):
    turn = 0.6 * cfg.looks.eye_degrees
    look = describe(yaw=turn, eyeLookOutLeft=0, eyeLookInRight=0, eyeLookInLeft=0.6, eyeLookOutRight=0.6)
    assert (look.gaze_name, look.head_name) == (["to camera"], ["head turned"])


def test_raised_brows_do_not_read_as_eyes_down(person, describe):
    """This person's eye reading drops whenever the brows go up, so it means nothing."""
    up = np.arange(len(person)) % 10 == 0
    for side in ("Left", "Right"):
        person.shape(f"browOuterUp{side}")[up] = 0.8
        person.shape(f"eyeLookDown{side}")[up] += 0.5
    assert describe().gaze_name == ["to camera"]
    assert describe(browOuterUp=0.05, eyeLookDown=0.6).gaze_name == ["down"]


def test_head_names(describe):
    assert describe(roll=15).head_name == ["head tilted"]
    assert describe(roll=0, pitch=12).head_name == ["chin up"]


def test_lowered_brow_counts_only_as_far_as_the_eyes_are_open(describe):
    """The grimace fix: a scowl with narrowed eyes is nearly a blink."""
    column = 1  # browDownLeft
    scowl = describe(browDown=0.6).shape[0, column]
    squint = describe(browDown=0.6, eyeBlink=0.33).shape[0, column]
    assert scowl > 0.3
    assert squint < 0.2 * scowl


# Looks for selection: 20 good laughs, then 6 plainer serious faces, then 4 plain asides.
@pytest.fixture
def mixed():
    n = np.arange(30)
    shape = np.zeros((30, 2))
    shape[:20, 0], shape[20:, 1] = 1.0, 1.0
    gaze = np.zeros((30, 2))
    gaze[26:, 0] = 40
    looks = Looks(shape, gaze, np.zeros((30, 3)), np.ones(30), ["laughing"] * 20 + ["serious"] * 10,
                  ["to camera"] * 26 + ["to the side"] * 4, [""] * 30, [""] * 30)  # fmt: skip
    return n * 10.0, np.linspace(1, 0.5, 30), looks


def test_first_pick_is_the_best_and_the_next_ones_look_different(mixed, cfg):
    assert spread(*mixed, 3, 5.0, 0.6, 3, cfg) == [0, 20, 26]


def test_strength_zero_takes_the_best_frames(mixed, cfg):
    assert spread(*mixed, 3, 5.0, 0.0, 3, cfg) == [0, 1, 2]


@pytest.mark.parametrize("strength", [0.0, 0.5, 1.0])
def test_never_more_than_three_of_a_look_even_if_places_stay_empty(mixed, cfg, strength):
    picks = spread(*mixed, 24, 5.0, strength, 3, cfg)
    assert len(picks) == 9
    keys = [mixed[2].title(i) for i in picks]
    assert max(keys.count(k) for k in keys) == 3


def test_time_gap_between_varied_picks(mixed, cfg):
    _, quality, looks = mixed
    t = np.arange(30) * 2.0
    picks = spread(t, quality, looks, 9, 5.0, 0.6, 3, cfg)
    assert np.diff(np.sort(t[picks])).min() >= 5


def test_a_hand_makes_two_frames_less_alike(mixed, cfg):
    one = mixed[2].only(0)
    assert similarity(one, one, cfg.looks)[0] == 1
    assert similarity(one.with_hand("hand on chin"), one, cfg.looks)[0] == pytest.approx(0.3)


def test_quality_ignores_gaze_head_and_kind_of_expression(track, cfg):
    """Moving the eyes or the head changes nothing as long as the frame is usable."""
    rejection = reject(track, cfg.rejection, 30)
    before = build_pool(track, rejection, score(track, rejection.keep, cfg.scoring), cfg)
    i = int(np.flatnonzero(before.usable)[5])
    track.yaw[i] += 5
    track.shape("eyeLookOutLeft")[i] = track.shape("eyeLookInRight")[i] = 0.9
    after = build_pool(track, rejection, score(track, rejection.keep, cfg.scoring), cfg)
    assert after.looks.gaze_name[i] == "to the side"
    for part in ("sharpness", "eyes", "mouth", "face_size"):
        assert after.parts[part][i] == before.parts[part][i]


def test_quiet_faces_become_candidates(track, cfg):
    """In the made-up track a grin has the only high expressiveness score."""
    rejection = reject(track, cfg.rejection, 30)
    pool = build_pool(track, rejection, score(track, rejection.keep, cfg.scoring), cfg)
    chosen = candidate_moments(pool, 12, 5.0, cfg)
    assert pool.usable[chosen].all()
    assert not {"big smile", "laughing"} >= {pool.looks.expression[i] for i in chosen}


def test_hidden_face_and_mid_word_mouth_are_left_out(track, cfg):
    track.score[:] = 0.93
    track.score[12] = 0.8
    rejection = reject(track, cfg.rejection, 30)
    scores = score(track, rejection.keep, cfg.scoring)
    pool = build_pool(track, rejection, scores, cfg)
    assert not pool.usable[12]
    full = scores.penalty >= cfg.scoring.talk_penalty * 0.99
    assert full.any()
    assert not pool.usable[full].any()


FACE = (100.0, 100.0, 300.0, 400.0)


def hand(tip: tuple[float, float], size: float = 130.0) -> np.ndarray:
    """A hand reaching up to one point: knuckles and wrist well below and outside."""
    points = np.full((21, 2), (tip[0] + (260 if tip[0] >= 200 else -260), tip[1] + 200.0))
    points[9] = points[0] + (0, -size)
    points[8] = tip
    return points


@pytest.mark.parametrize(
    ("tip", "name"),
    [((295, 120), "hand at temple"), ((200, 110), "hand on forehead"), ((200, 390), "hand on chin"),
     ((298, 270), "hand on cheek"), ((200, 270), "hand over mouth"), ((350, 250), "hand raised"),
     ((600, 250), "")],
)  # fmt: skip
def test_gestures(tip, name, cfg):
    assert gesture([hand(tip)], FACE, cfg.hands) == name


def test_tiny_hand_is_not_a_hand(cfg):
    assert gesture([hand((200, 390), size=30)], FACE, cfg.hands) == ""
    assert gesture([], FACE, cfg.hands) == ""


def test_file_name_part():
    assert _slug("thoughtful, hand on chin") == "thoughtful-hand-on-chin"


def test_looks_and_gazes_are_counted(mixed):
    looks = mixed[2]
    picks = [Candidate(0.0, None, None, 0.0, 0.0, {}, look=looks.only(i)) for i in (0, 1, 20, 26)]
    assert count_looks(picks) == {
        "distinct_looks": 3,
        "distinct_expressions": 2,
        "gaze_counts": {"to camera": 3, "down": 0, "up": 0, "to the side": 1},
    }


def test_grouped_sheet_fits_groups_side_by_side(cfg):
    o = cfg.output
    tile = (np.zeros((30, 20, 3), np.uint8), "x")
    row = grouped_sheet([("a", [tile] * 4), ("b", [tile] * 2)], o)
    two_rows = grouped_sheet([("a", [tile] * 4), ("b", [tile] * 3)], o)
    assert row.shape[1] == two_rows.shape[1]
    assert two_rows.shape[0] > 1.9 * (row.shape[0] - 20)


def test_flags_and_config_check_the_dial(cfg, tmp_path):
    args = parse_args(cfg, ["a.mp4"])
    assert (args.selection, args.count) == ("variety", 24)
    assert parse_args(cfg, ["a.mp4", "--variety-strength", "0"]).variety_strength == 0
    with pytest.raises(SystemExit):
        parse_args(cfg, ["a.mp4", "--variety-strength", "1.5"])
    text = (cfg.root / "config.toml").read_text()
    for old, new in (('selection = "variety"', 'selection = "both"'), ("variety_strength = 0.5", "variety_strength = 2")):
        (tmp_path / "config.toml").write_text(text.replace(old, new))
        with pytest.raises(ConfigError):
            load_config(tmp_path / "config.toml")
