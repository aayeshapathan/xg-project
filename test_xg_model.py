"""Simple tests for xg_model.py.  Run with:  pytest"""
import json
import math

import numpy as np
import pandas as pd
import pytest

import xg_model as xg


# ---------- geometry and features ----------
def test_distance_and_angle():
    assert xg.distance_to_goal(108, 40) == pytest.approx(12.0)
    # u=(12,-4), v=(12,4): cos = (144-16)/160 = 0.8
    assert xg.shot_angle(108, 40) == pytest.approx(math.acos(0.8))
    assert xg.shot_angle(100, 40) > xg.shot_angle(90, 40)          # closer = wider angle
    assert xg.shot_angle(105, 30) == pytest.approx(xg.shot_angle(105, 50))   # symmetric


def test_triangle_and_line_distance():
    s = np.array([108.0, 40.0])
    assert xg.point_in_triangle(np.array([114.0, 40.0]), s, xg.P1, xg.P2)
    assert not xg.point_in_triangle(np.array([114.0, 55.0]), s, xg.P1, xg.P2)
    assert xg.distance_to_line(np.array([114.0, 43.0]), s, xg.G) == pytest.approx(3.0)


def test_union_overlap():
    assert xg.union_overlap([(0, 2), (1, 3)], 0, 10) == pytest.approx(3)
    assert xg.union_overlap([(-5, 1)], 0, 10) == pytest.approx(1)
    assert xg.union_overlap([], 0, 1) == 0


def ff_array(rows):   # x, y, teammate, actor, keeper
    return np.array(rows, dtype=float)


def test_freeze_frame_features():
    x, y = 108.0, 40.0
    ff = ff_array([[119, 40, 0, 0, 1],     # goalkeeper on the line
                   [112, 40, 0, 0, 0],     # defender in the lane
                   [100, 40, 0, 0, 0],     # defender behind the shooter
                   [110, 30, 1, 0, 0]])    # teammate
    f = xg.freeze_frame_features(x, y, ff)
    assert f["gk_visible"] == 1 and f["gk_dist_goal_line"] == pytest.approx(1.0)
    assert f["gk_dist_shooter"] == pytest.approx(11.0)
    assert f["n_def_visible"] == 2 and f["n_teammates_visible"] == 1
    assert f["n_def_in_lane"] == 1 and f["n_def_ahead"] == 1
    assert f["nearest_def_dist"] == pytest.approx(4.0)
    for k in ("lane_obstruction", "gk_coverage", "open_goal_fraction"):
        assert 0 <= f[k] <= 1
    # a defender behind the shooter cannot block
    ff2 = ff_array([[119, 40, 0, 0, 1], [100, 40, 0, 0, 0]])
    assert xg.freeze_frame_features(x, y, ff2)["lane_obstruction"] == 0


def test_missing_freeze_frame_and_missing_keeper():
    f = xg.freeze_frame_features(100, 40, None)
    assert f["ff_available"] == 0 and f["gk_visible"] == 0 and np.isnan(f["nearest_def_dist"])
    f = xg.freeze_frame_features(100, 40, ff_array([[110, 40, 0, 0, 0]]))
    assert f["gk_visible"] == 0 and np.isnan(f["gk_dist_shooter"]) and f["n_def_visible"] == 1


def test_mirror_and_parse():
    ff = ff_array([[10, 20, 0, 0, 1]])
    x, y, m = xg.mirror(15.0, 30.0, ff)
    assert (x, y) == (105.0, 50.0) and m[0, 0] == 110 and m[0, 1] == 60
    x2, y2, m2 = xg.mirror(x, y, m)
    assert (x2, y2) == (15.0, 30.0) and np.allclose(m2, ff)
    assert xg.parse_ff(None) is None
    assert xg.parse_ff("[[1,2,0,0,1]]").shape == (1, 5)


# ---------- calibration and metrics ----------
def fake_predictions(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.beta(1, 8, n)
    return (rng.random(n) < p).astype(int), p


def test_metrics_for_calibrated_model():
    y, p = fake_predictions()
    assert xg.calibration_slope(y, p) == pytest.approx(1.0, abs=0.06)
    assert xg.calibration_intercept(y, p) == pytest.approx(0.0, abs=0.05)


def test_metrics_detect_miscalibration():
    y, p = fake_predictions()
    assert xg.calibration_intercept(y, np.clip(p * 1.5, 0, 0.99)) < -0.2
    assert xg.calibration_slope(y, 1 / (1 + np.exp(-2 * xg.logit(p)))) < 0.7


def test_calibrators_fix_distortion():
    y, p = fake_predictions()
    q = 1 / (1 + np.exp(-(0.5 + 1.8 * xg.logit(p))))
    base = xg.all_metrics(y, q)["log_loss"]
    for method in ("platt", "isotonic"):
        assert xg.all_metrics(y, xg.fit_calibrator(method, q, y)(q))["log_loss"] < base
    iso = xg.fit_calibrator("isotonic", q, y)
    grid = np.linspace(q.min(), q.max(), 200)
    assert np.all(np.diff(iso(grid)) >= -1e-12)


def test_reliability_bins_count_every_shot():
    y, p = fake_predictions(5000)
    t = xg.reliability_table(y, p)
    assert t.n.sum() == len(y) and t.goals.sum() == y.sum()
    assert ((t.obs_low <= t.obs_rate) & (t.obs_rate <= t.obs_high)).all()


def test_constant_rate_model():
    m = xg.ConstantRate().fit(np.zeros((4, 1)), np.array([1, 0, 0, 0]))
    assert np.allclose(m.predict_proba(np.zeros((3, 1)))[:, 1], 0.25)


def test_bootstrap_interval_contains_estimate():
    y, p = fake_predictions(4000)
    groups = np.arange(len(y)) // 25
    ci, d = xg.match_bootstrap(y, {"a": p, "b": np.full(len(y), y.mean())}, groups, 100, diffs=[("a", "b")])
    r = ci[(ci.model == "a") & (ci.metric == "log_loss")].iloc[0]
    assert r.ci_low <= r.estimate <= r.ci_high
    assert d[d.metric == "log_loss"].estimate.iloc[0] < 0


# ---------- extraction and cleaning ----------
def make_event(i, kind, ts, team=1, poss=1, period=1, **extra):
    e = {"id": f"id{i}", "index": i, "period": period, "timestamp": ts, "minute": 1, "second": 0,
         "type": {"name": kind}, "possession": poss, "team": {"id": team},
         "play_pattern": {"name": "Regular Play"}, "location": [100.0, 40.0]}
    e.update(extra)
    return e


def make_shot(i, ts, outcome="Goal", shot_type="Open Play", period=1, key=None, **extra):
    s = {"outcome": {"name": outcome}, "body_part": {"name": "Right Foot"}, "technique": {"name": "Normal"},
         "type": {"name": shot_type}, "statsbomb_xg": 0.3, "end_location": [120, 40, 1],
         "freeze_frame": [{"location": [119, 40], "teammate": False, "position": {"name": "Goalkeeper"}}]}
    if key:
        s["key_pass_id"] = key
    return make_event(i, "Shot", ts, period=period, shot=s, **extra)


def test_extraction():
    events = [
        make_event(1, "Pass", "00:00:01.0", **{"pass": {"length": 20.0, "height": {"name": "High Pass"}, "cross": True}}),
        make_shot(2, "00:00:03.0", "Saved", key="id1"),
        make_shot(3, "00:00:05.0", "Goal"),
        make_event(4, "Own Goal Against", "00:00:09.0"),
    ]
    rows, meta = xg.extract_match_shots(events, 99)
    assert len(rows) == 2 and meta["own_goal_events"] == 1
    a, b = rows
    assert a["follows_pass"] and a["pass_cross"] and a["pass_height"] == "High Pass" and a["pass_length"] == 20.0
    assert a["prev_shot_outcome"] is None
    assert b["prev_shot_outcome"] == "Saved" and b["prev_shot_gap_s"] == 2.0 and not b["follows_pass"]
    assert json.loads(a["ff"])[0][4] == 1      # keeper found from the position name
    assert b["possession_duration"] == 4.0


def test_possession_duration_stops_at_the_shot():
    """Events after the shot (e.g. the restart after a goal) must not change the duration."""
    base = [make_event(1, "Pass", "00:00:10.0"), make_shot(2, "00:00:14.0", "Goal")]
    later = base + [make_event(3, "Pass", "00:00:40.0"), make_event(4, "Pass", "00:00:55.0")]
    d1 = xg.extract_match_shots(base, 1)[0][0]["possession_duration"]
    d2 = xg.extract_match_shots(later, 1)[0][0]["possession_duration"]
    assert d1 == d2 == 4.0


def test_rounding_coordinates():
    ff = json.dumps([[110.4, 39.6, 0, 0, 1]])
    shots = pd.DataFrame([{"match_id": 1, "event_id": "e", "competition_id": 1, "season_id": 1, "competition_label": "x",
                           "split": "test", "goal": 0, "shot_x": 100.4, "shot_y": 40.6, "ff": ff, "body_part": "Head",
                           "technique": "Normal", "shot_type": "Open Play", "play_pattern": "Regular Play",
                           "first_time": False, "under_pressure": False, "one_on_one": False, "open_goal": False,
                           "follows_dribble": False, "follows_pass": False, "pass_through_ball": False, "pass_cross": False,
                           "pass_length": None, "pass_height": None, "prev_shot_outcome": None, "prev_shot_gap_s": np.nan,
                           "minute": 3, "period": 1, "possession_duration": 2.0, "statsbomb_xg": 0.1}])
    f, _ = xg.build_features(shots, round_coords=True)
    assert f.shot_x.iloc[0] == 100 and f.shot_y.iloc[0] == 41 and f.gk_dist_goal_line.iloc[0] == 10


def test_cleaning_and_target():
    events = [make_shot(1, "00:00:01.0", "Goal"), make_shot(2, "00:00:02.0", "Off T"),
              make_shot(3, "00:00:03.0", "Goal", shot_type="Penalty"), make_shot(4, "00:00:04.0", "Goal", period=5)]
    rows, _ = xg.extract_match_shots(events, 1)
    shots, penalties, log = xg.clean_shots(pd.DataFrame(rows))
    assert len(shots) == 2 and len(penalties) == 1
    assert shots["goal"].tolist() == [1, 0] and penalties["goal"].tolist() == [1]
    assert log.loc[log.step.str.contains("shoot-out"), "excluded"].iloc[0] == 1
    assert log.iloc[0]["remaining"] == 4


# ---------- the whole feature + model chain on fake shots ----------
def test_features_and_models_run_end_to_end():
    rng = np.random.default_rng(1)
    events, i = [], 0
    for m in range(60):
        evs = []
        for k in range(8):
            i += 1
            evs.append(make_shot(k + 1, f"00:{k:02d}:00.0", rng.choice(["Goal", "Saved", "Off T", "Blocked"], p=[.15, .3, .3, .25])))
            evs[-1]["location"] = [float(rng.uniform(90, 118)), float(rng.uniform(25, 55))]
            evs[-1]["id"] = f"m{m}_{k}"      # event ids must be unique across matches
        rows, _ = xg.extract_match_shots(evs, m)
        events.extend(rows)
    shots, _, _ = xg.clean_shots(pd.DataFrame(events).assign(competition_label="x", competition_id=1, season_id=1, split="dev"))
    feats, flips = xg.build_features(shots)
    xg.check_features(feats)
    folds = xg.assign_folds(feats)
    assert sorted(set(folds)) == list(range(5))
    for a in set(feats.match_id):     # a match is never split over folds
        assert len(set(folds[feats.match_id == a])) == 1
    for kind, params in [("lr", {"C": 1.0}), ("gb", {"max_depth": 3, "max_iter": 20})]:
        for exp in "AD":
            oof = xg.out_of_fold(feats, xg.features_for(exp), kind, params, folds)
            assert oof.shape == (len(feats),) and ((oof >= 0) & (oof <= 1)).all()
