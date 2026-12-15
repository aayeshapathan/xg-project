"""
Open, calibrated xG (expected goals) model on StatsBomb Open Data (men's football).

Run everything:        python xg_model.py
Run one stage:         python xg_model.py --stage evaluate
Quick test (tiny run): python xg_model.py --quick

Stages, in order: extract -> features -> train -> evaluate -> latency -> figures
Finished work is reused, so a stopped run can be restarted (delete data/processed/cache to retrain).
"""
import argparse
import json
import logging
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.patches import Circle, Polygon, Rectangle
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
log = logging.getLogger("xg")

# =============================================================================
# 1. Settings
# =============================================================================
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
FIGURES = ROOT / "figures"
SPLITS_DIR = ROOT / "splits"

SEED = 42
BASE_URL = os.environ.get("STATSBOMB_BASE_URL", "https://raw.githubusercontent.com/statsbomb/open-data/master/data")
LOCAL_DIR = os.environ.get("STATSBOMB_LOCAL_DIR") or None
WORKERS = 12

# (competition_id, season_id) -> split
# Development: the four complete 2015/16 league seasons. Every season in the open data where ONE team
# plays in every match (Barcelona La Liga seasons, Leverkusen Bundesliga 2015/16 and 2023/24, PSG Ligue 1
# 2021/22 and 2022/23, Arsenal Premier League 2003/04, Inter Miami MLS 2023) is left out by one rule.
SELECTION = {
    "dev": [(2, 27), (11, 27), (12, 27), (7, 27)],
    # main held-out test: men's international tournaments with the current data version
    "test": [(43, 106), (55, 43), (55, 282), (223, 282), (1267, 107)],
    # World Cup 2018 is on an older data version (1.0.2) with whole-number coordinates: reported separately
    "wc2018": [(43, 3)],
    # extra out-of-distribution test: a complete domestic league season far from the training data
    "isl": [(1238, 108)],
    # transfer test: women's international tournaments (model is trained on men's football only)
    "women": [(72, 30), (72, 107), (53, 106), (53, 315)],
}
SPLIT_LABELS = {"dev": "Development (men's leagues 2015/16)", "test": "Held-out men's tournaments",
                "wc2018": "World Cup 2018 (older data version)", "isl": "Indian Super League 2021/22",
                "women": "Women's tournaments (transfer)"}
SHORT = {"FIFA World Cup 2022": "WC 2022", "UEFA Euro 2020": "Euro 2020", "UEFA Euro 2024": "Euro 2024",
         "Copa America 2024": "Copa 2024", "African Cup of Nations 2023": "AFCON 2023",
         "FIFA World Cup 2018": "WC 2018", "Indian Super league 2021/2022": "ISL 2021/22",
         "Women's World Cup 2019": "WWC 2019", "Women's World Cup 2023": "WWC 2023",
         "UEFA Women's Euro 2022": "W-Euro 2022", "UEFA Women's Euro 2025": "W-Euro 2025",
         "Premier League 2015/2016": "PL 2015/16", "La Liga 2015/2016": "La Liga 2015/16",
         "Serie A 2015/2016": "Serie A 2015/16", "Ligue 1 2015/2016": "Ligue 1 2015/16"}

PITCH_X, PITCH_Y = 120.0, 80.0
GOAL_X, GOAL_Y = 120.0, 40.0
POST_LOW, POST_HIGH = 36.0, 44.0
GK_RADIUS = 1.0
DEF_RADIUS = 0.5
DENSITY_SIGMA = 3.0
NEAR_RADII = (2.0, 5.0)
REBOUND_CAP = 30.0

N_SPLITS = 5
CAL_FOLD = 0              # one grouped dev fold (about 20% of dev matches) is kept aside to fit calibrators
BOOT_TEST, BOOT_SMALL, BOOT_DEV = 1000, 1000, 300
CLIP = (1e-4, 1 - 1e-4)
REL_EDGES = [0.0, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.60, 1.0]   # fixed reliability bins

LR_C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0, 100.0]
GB_N_CONFIGS = 14
GB_SPACE = {
    "max_depth": [3, 4, 5],
    "learning_rate": [0.02, 0.03, 0.05],
    "max_iter": [200, 400, 600],
    "min_samples_leaf": [10, 20, 40],
    "l2_regularization": [0.0, 1.0, 5.0],
}

EXPERIMENTS = {
    "A": ["basic"],
    "B": ["basic", "freeze_frame"],
    "C": ["basic", "freeze_frame", "passing"],
    "D": ["basic", "freeze_frame", "passing", "rebound", "match"],
}
EXP_LABELS = {"A": "A: basic", "B": "B: + freeze-frame", "C": "C: + passing", "D": "D: + rebound, match"}
LOGO_GROUPS = ["basic", "freeze_frame", "passing", "rebound", "match"]
KINDS = ["lr", "gb"]
KIND_NAMES = {"lr": "Logistic regression", "gb": "Gradient boosting"}


# =============================================================================
# 2. Download and extract shots
# =============================================================================
def get_json(path, cache=True):
    """Read a StatsBomb json file: local clone first, then data/raw cache, then download."""
    if LOCAL_DIR and (Path(LOCAL_DIR) / path).exists():
        return json.loads((Path(LOCAL_DIR) / path).read_text(encoding="utf-8"))
    cached = RAW / path
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    url = f"{BASE_URL}/{path}"
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=90)
            r.raise_for_status()
            if cache:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(r.content)
            return r.json()
        except (requests.RequestException, ValueError):
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"could not download {url} (check internet, or set STATSBOMB_LOCAL_DIR)")


def matches_table(selection=SELECTION):
    rows = []
    for split, comps in selection.items():
        for cid, sid in comps:
            for m in get_json(f"matches/{cid}/{sid}.json"):
                rows.append({"match_id": m["match_id"], "split": split, "competition_id": cid, "season_id": sid,
                             "competition_name": m["competition"]["competition_name"],
                             "season_name": m["season"]["season_name"], "match_date": m.get("match_date"),
                             "home_team": m["home_team"]["home_team_name"], "away_team": m["away_team"]["away_team_name"],
                             "data_version": (m.get("metadata") or {}).get("data_version")})
    df = pd.DataFrame(rows)
    df["competition_label"] = df["competition_name"] + " " + df["season_name"]
    return df.sort_values(["split", "competition_label", "match_date", "match_id"]).reset_index(drop=True)


def single_team_seasons():
    """Men's seasons in the open data where one team plays in every match (rule used to exclude them)."""
    out = []
    for c in get_json("competitions.json"):
        if c["competition_gender"] != "male":
            continue
        ms = get_json(f"matches/{c['competition_id']}/{c['season_id']}.json")
        if len(ms) < 5:
            continue
        teams = pd.Series([m["home_team"]["home_team_name"] for m in ms] + [m["away_team"]["away_team_name"] for m in ms])
        top, n = teams.value_counts().index[0], teams.value_counts().iloc[0]
        if n == len(ms):
            out.append({"competition": f"{c['competition_name']} {c['season_name']}", "matches": len(ms), "team_in_every_match": top})
    return pd.DataFrame(out)


def ts_seconds(ts):
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def name_of(d, key):
    v = d.get(key)
    return v["name"] if isinstance(v, dict) else None


def compact_freeze_frame(ff):
    """Freeze frame as a small json string: [[x, y, teammate, actor, keeper], ...]."""
    if not ff:
        return None
    out = []
    for p in ff:
        loc = p.get("location")
        if not loc:
            continue
        keeper = bool(p.get("keeper")) or (p.get("position") or {}).get("name") == "Goalkeeper"
        out.append([round(float(loc[0]), 2), round(float(loc[1]), 2),
                    int(bool(p.get("teammate"))), int(bool(p.get("actor"))), int(keeper)])
    return json.dumps(out, separators=(",", ":")) if out else None


def extract_match_shots(events, match_id):
    """One row per shot. Every input uses only events at or before the shot; statsbomb_xg is kept as a benchmark."""
    events = sorted(events, key=lambda e: e["index"])
    by_id = {e["id"]: e for e in events}
    meta = {"match_id": match_id,
            "own_goal_events": sum(e["type"]["name"] == "Own Goal Against" for e in events)}

    rows = []
    poss_start = {}          # first timestamp seen so far in each (period, possession), in event order
    for i, e in enumerate(events):
        key = (e["period"], e["possession"])
        t = ts_seconds(e["timestamp"])
        if key not in poss_start:
            poss_start[key] = t
        if e["type"]["name"] != "Shot":
            continue
        sh = e["shot"]
        loc = e.get("location") or [np.nan, np.nan]
        team = e["team"]["id"]

        prev, j = None, i - 1
        while j >= 0 and events[j]["possession"] == e["possession"] and events[j]["period"] == e["period"]:
            if events[j]["type"]["name"] == "Shot" and events[j]["team"]["id"] == team:
                prev = events[j]
                break
            j -= 1

        kp = by_id.get(sh.get("key_pass_id"))
        pz = kp["pass"] if kp is not None and "pass" in kp else {}

        rows.append({
            "match_id": match_id, "event_id": e["id"], "period": e["period"], "minute": e["minute"],
            "possession": e["possession"], "team_id": team, "play_pattern": name_of(e, "play_pattern"),
            "shot_x": float(loc[0]), "shot_y": float(loc[1]),
            "under_pressure": bool(e.get("under_pressure", False)),
            "outcome": name_of(sh, "outcome"), "body_part": name_of(sh, "body_part"),
            "technique": name_of(sh, "technique"), "shot_type": name_of(sh, "type"),
            "first_time": bool(sh.get("first_time", False)), "one_on_one": bool(sh.get("one_on_one", False)),
            "open_goal": bool(sh.get("open_goal", False)), "follows_dribble": bool(sh.get("follows_dribble", False)),
            "ff": compact_freeze_frame(sh.get("freeze_frame")),
            "follows_pass": kp is not None, "pass_length": pz.get("length"), "pass_height": name_of(pz, "height"),
            "pass_through_ball": bool(pz.get("through_ball", False)) or name_of(pz, "technique") == "Through Ball",
            "pass_cross": bool(pz.get("cross", False)),
            "prev_shot_outcome": name_of(prev["shot"], "outcome") if prev else None,
            "prev_shot_gap_s": (t - ts_seconds(prev["timestamp"])) if prev else np.nan,
            # start of the possession up to the shot only (never the whole possession, which can end with the goal)
            "possession_duration": t - poss_start[key],
            "statsbomb_xg": sh.get("statsbomb_xg"),
        })
    return rows, meta


def extract_all(matches):
    shots, metas, failed = [], [], []

    def work(mid):
        return extract_match_shots(get_json(f"events/{mid}.json", cache=False), mid)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = {ex.submit(work, mid): mid for mid in matches["match_id"]}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                rows, meta = fut.result()
                shots.extend(rows)
                metas.append(meta)
            except Exception as exc:
                log.error("match %s failed: %s", futures[fut], exc)
                failed.append(futures[fut])
            if k % 200 == 0:
                log.info("%d / %d matches done", k, len(matches))
    shots = pd.DataFrame(shots).merge(
        matches[["match_id", "competition_id", "season_id", "competition_label", "split"]], on="match_id", how="left")
    return shots, pd.DataFrame(metas), failed


def clean_shots(df):
    """Remove shots we do not model. Returns (shots, penalties, exclusion_log)."""
    rows = []

    def drop(label, mask, d):
        rows.append({"step": label, "excluded": int(mask.sum()), "remaining": len(d) - int(mask.sum())})
        return d.loc[~mask]

    d = df.copy()
    rows.append({"step": "all shot events extracted", "excluded": 0, "remaining": len(d)})
    d = drop("duplicate event ids", d.duplicated("event_id"), d)
    d = drop("penalty shoot-out (period 5)", d["period"] == 5, d)
    d = drop("missing shot location", d["shot_x"].isna() | d["shot_y"].isna(), d)
    outside = (d["shot_x"] < 0) | (d["shot_x"] > PITCH_X) | (d["shot_y"] < 0) | (d["shot_y"] > PITCH_Y)
    d = drop("location outside pitch bounds", outside, d)
    d = drop("missing outcome", d["outcome"].isna(), d)
    is_pen = d["shot_type"] == "Penalty"
    penalties = d.loc[is_pen].reset_index(drop=True)
    d = drop("penalties (evaluated separately)", is_pen, d).reset_index(drop=True)
    d["goal"] = (d["outcome"] == "Goal").astype(int)
    penalties["goal"] = (penalties["outcome"] == "Goal").astype(int)
    return d, penalties, pd.DataFrame(rows)


# =============================================================================
# 3. Geometry
# =============================================================================
G = np.array([GOAL_X, GOAL_Y])
P1 = np.array([GOAL_X, POST_LOW])
P2 = np.array([GOAL_X, POST_HIGH])


def distance_to_goal(x, y):
    return np.hypot(GOAL_X - x, GOAL_Y - y)


def shot_angle(x, y):
    """Angle of the goal mouth seen from the shooter: arccos(u.v / |u||v|)."""
    ux, uy = GOAL_X - x, POST_LOW - y
    vx, vy = GOAL_X - x, POST_HIGH - y
    den = np.hypot(ux, uy) * np.hypot(vx, vy)
    cos = np.clip((ux * vx + uy * vy) / np.where(den == 0, np.nan, den), -1.0, 1.0)
    return np.arccos(cos)


def point_in_triangle(p, a, b, c):
    def sign(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = sign(p, a, b), sign(p, b, c), sign(p, c, a)
    has_neg = d1 < 0 or d2 < 0 or d3 < 0
    has_pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_neg and has_pos)


def distance_to_line(p, a, b):
    """Distance from point p to the infinite line through a and b."""
    ab = b - a
    n = np.hypot(*ab)
    if n == 0:
        return float(np.hypot(*(p - a)))
    return float(abs(ab[0] * (a[1] - p[1]) - ab[1] * (a[0] - p[0])) / n)


def goal_interval(x, y):
    a1 = math.atan2(POST_LOW - y, GOAL_X - x)
    a2 = math.atan2(POST_HIGH - y, GOAL_X - x)
    return min(a1, a2), max(a1, a2)


def blocker_interval(sx, sy, bx, by, radius):
    """Angles hidden by a disc at (bx, by) seen from the shooter. None if the player is not in front of the shooter."""
    if bx <= sx:
        return None
    d = math.hypot(bx - sx, by - sy)
    phi = math.atan2(by - sy, bx - sx)
    delta = math.asin(min(1.0, radius / d)) if d > 0 else math.pi / 2
    return phi - delta, phi + delta


def union_overlap(intervals, lo, hi):
    """Length of the union of the intervals, clipped to [lo, hi]."""
    clipped = sorted((max(a, lo), min(b, hi)) for a, b in intervals if b > lo and a < hi)
    total, cur_a, cur_b = 0.0, None, None
    for a, b in clipped:
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        total += cur_b - cur_a
    return total


# =============================================================================
# 4. Features
# =============================================================================
# name: (group, type, description)
FEATURES = {
    # basic shot features
    "shot_x": ("basic", "numeric", "Shot x-coordinate (0-120, attack towards x=120 after direction normalisation)."),
    "shot_y": ("basic", "numeric", "Shot y-coordinate (0-80; 40 is the pitch centre line)."),
    "distance": ("basic", "numeric", "Euclidean distance from the shot to the goal centre (120,40)."),
    "angle": ("basic", "numeric", "Angle (rad) subtended by the goal mouth: arccos(u.v/|u||v|), u,v = vectors from the shot to the two posts."),
    "body_part": ("basic", "categorical", "Body part used (Right Foot, Left Foot, Head, Other)."),
    "technique": ("basic", "categorical", "Shot technique (Normal, Volley, Half Volley, Lob, Overhead Kick, Backheel, Diving Header)."),
    "shot_type": ("basic", "categorical", "Open Play, Free Kick, Corner or Kick Off (penalties excluded from the primary model)."),
    "first_time": ("basic", "binary", "Shot taken first time (no control touch)."),
    "under_pressure": ("basic", "binary", "Shooter under defensive pressure (StatsBomb annotation)."),
    "one_on_one": ("basic", "binary", "One-on-one with the goalkeeper (annotation at the shot)."),
    "open_goal": ("basic", "binary", "Open-goal annotation at the shot."),
    "follows_dribble": ("basic", "binary", "Shot immediately follows a dribble."),
    "play_pattern": ("basic", "categorical", "Play pattern of the possession (Regular Play, From Corner, From Counter, ...)."),
    # freeze-frame features
    "ff_available": ("freeze_frame", "binary", "Shot has a freeze-frame (missingness indicator; when 0 all freeze-frame features are missing and imputed)."),
    "gk_visible": ("freeze_frame", "binary", "Opposing goalkeeper visible in the freeze-frame (missingness indicator)."),
    "gk_dist_goal_line": ("freeze_frame", "numeric", "Goalkeeper distance from the goal line: 120 - gk_x (equivalent to GK x-position)."),
    "gk_off_centre": ("freeze_frame", "numeric", "Goalkeeper lateral displacement from the goal centre: |gk_y - 40|."),
    "gk_line_offset": ("freeze_frame", "numeric", "Perpendicular distance of the goalkeeper from the shooter-to-goal-centre line (positioning relative to the shot line)."),
    "gk_dist_shooter": ("freeze_frame", "numeric", "Distance between shooter and goalkeeper."),
    "gk_coverage": ("freeze_frame", "numeric", f"Fraction of the goal-mouth angle blocked by the goalkeeper modelled as a disc of radius {GK_RADIUS}."),
    "nearest_def_dist": ("freeze_frame", "numeric", "Distance to the nearest visible opposing outfield player."),
    "mean_def_dist": ("freeze_frame", "numeric", "Mean distance to visible opposing outfield players."),
    "n_def_in_lane": ("freeze_frame", "numeric", "Opposing outfield players inside the triangle (shooter, post 1, post 2)."),
    "n_def_ahead": ("freeze_frame", "numeric", "Opposing outfield players between the shooter and the goal line (x greater than shooter x)."),
    "n_def_within_2": ("freeze_frame", "numeric", "Opposing outfield players within 2 units of the shooter."),
    "n_def_within_5": ("freeze_frame", "numeric", "Opposing outfield players within 5 units of the shooter."),
    "n_def_visible": ("freeze_frame", "numeric", "Number of visible opposing outfield players."),
    "n_teammates_visible": ("freeze_frame", "numeric", "Number of visible teammates (excluding the shooter)."),
    "def_density": ("freeze_frame", "numeric", f"Gaussian-kernel defender density: sum_i exp(-d_i^2/(2*{DENSITY_SIGMA}^2))."),
    "lane_obstruction": ("freeze_frame", "numeric", f"Fraction of the goal-mouth angle blocked by the union of outfield defenders (discs, radius {DEF_RADIUS})."),
    "open_goal_fraction": ("freeze_frame", "numeric", "1 - fraction of the goal-mouth angle blocked by defenders and goalkeeper together."),
    # passing features
    "follows_pass": ("passing", "binary", "Shot has a key pass (StatsBomb key_pass_id) preceding it."),
    "pass_length": ("passing", "numeric", "Length of the key pass (missing if none)."),
    "pass_height": ("passing", "categorical", "Key-pass height (Ground, Low, High Pass; None if no key pass)."),
    "pass_through_ball": ("passing", "binary", "Key pass was a through ball."),
    "pass_cross": ("passing", "binary", "Key pass was a cross."),
    # rebound features
    "prev_shot_outcome": ("rebound", "categorical", "Outcome of the previous shot by the same team in the same possession ('None' = not a follow-up shot; this doubles as the rebound indicator)."),
    "time_since_prev_shot": ("rebound", "numeric", f"Seconds since the previous shot in the possession, capped at {REBOUND_CAP:.0f} (cap also used when there is none)."),
    # match context
    "minute": ("match", "numeric", "Match minute of the shot."),
    "half": ("match", "numeric", "Period of the match (1,2 = halves; 3,4 = extra time)."),
    "possession_duration": ("match", "numeric", "Seconds from the first event of the possession to the shot."),
}

GROUPS = {}
for _name, (_group, _kind, _desc) in FEATURES.items():
    GROUPS.setdefault(_group, []).append(_name)


def features_for(exp):
    return [f for g in EXPERIMENTS[exp] for f in GROUPS[g]]


def split_by_kind(features):
    num = [f for f in features if FEATURES[f][1] == "numeric"]
    binary = [f for f in features if FEATURES[f][1] == "binary"]
    cat = [f for f in features if FEATURES[f][1] == "categorical"]
    return num, binary, cat


def parse_ff(ff_json):
    if ff_json is None or (isinstance(ff_json, float) and math.isnan(ff_json)):
        return None
    return np.array(json.loads(ff_json), dtype=float).reshape(-1, 5)


def mirror(x, y, ff):
    """Rotate 180 degrees so a shot at the x=0 goal looks like a shot at the x=120 goal."""
    if ff is not None and len(ff):
        ff = ff.copy()
        ff[:, 0] = PITCH_X - ff[:, 0]
        ff[:, 1] = PITCH_Y - ff[:, 1]
    return PITCH_X - x, PITCH_Y - y, ff


def freeze_frame_features(x, y, ff):
    """Goalkeeper and defender features from one freeze-frame (ff columns: x, y, teammate, actor, keeper)."""
    names = ["gk_x", "gk_y", "gk_dist_goal_line", "gk_off_centre", "gk_line_offset", "gk_dist_shooter",
             "gk_coverage", "nearest_def_dist", "mean_def_dist", "n_def_in_lane", "n_def_ahead",
             "n_def_within_2", "n_def_within_5", "n_def_visible", "n_teammates_visible", "def_density",
             "lane_obstruction", "open_goal_fraction"]
    out = {k: np.nan for k in names}
    out["ff_available"] = int(ff is not None)
    out["gk_visible"] = 0
    if ff is None:
        return out

    s = np.array([x, y])
    teammate, actor, keeper = ff[:, 2] == 1, ff[:, 3] == 1, ff[:, 4] == 1
    opp = ~teammate
    out["n_teammates_visible"] = int((teammate & ~actor).sum())
    gk = ff[opp & keeper]
    defenders = ff[opp & ~keeper][:, :2]
    out["n_def_visible"] = len(defenders)

    if len(defenders):
        d = np.hypot(defenders[:, 0] - x, defenders[:, 1] - y)
        out["nearest_def_dist"] = float(d.min())
        out["mean_def_dist"] = float(d.mean())
        out["n_def_within_2"] = int((d <= NEAR_RADII[0]).sum())
        out["n_def_within_5"] = int((d <= NEAR_RADII[1]).sum())
        out["def_density"] = float(np.exp(-d ** 2 / (2 * DENSITY_SIGMA ** 2)).sum())
        out["n_def_ahead"] = int((defenders[:, 0] > x).sum())
        out["n_def_in_lane"] = int(sum(point_in_triangle(p, s, P1, P2) for p in defenders))
    else:   # freeze-frame exists but no outfield opponent is visible
        out.update(n_def_within_2=0, n_def_within_5=0, def_density=0.0, n_def_ahead=0, n_def_in_lane=0)

    lo, hi = goal_interval(x, y)
    width = hi - lo
    def_int = [iv for iv in (blocker_interval(x, y, bx, by, DEF_RADIUS) for bx, by in defenders) if iv]
    if width > 1e-9:
        out["lane_obstruction"] = union_overlap(def_int, lo, hi) / width

    gk_int = None
    if len(gk):
        gx, gy = gk[0, 0], gk[0, 1]
        out["gk_visible"] = 1
        out["gk_x"], out["gk_y"] = gx, gy
        out["gk_dist_goal_line"] = GOAL_X - gx
        out["gk_off_centre"] = abs(gy - GOAL_Y)
        out["gk_dist_shooter"] = float(math.hypot(gx - x, gy - y))
        out["gk_line_offset"] = distance_to_line(np.array([gx, gy]), s, G)
        gk_int = blocker_interval(x, y, gx, gy, GK_RADIUS)
        if width > 1e-9:
            out["gk_coverage"] = union_overlap([gk_int] if gk_int else [], lo, hi) / width
    if width > 1e-9:
        blocked = def_int + ([gk_int] if gk_int else [])
        out["open_goal_fraction"] = 1.0 - union_overlap(blocked, lo, hi) / width
    return out


def round_freeze_frame(ff_json):
    ff = parse_ff(ff_json)
    if ff is None:
        return None
    ff[:, :2] = np.round(ff[:, :2])
    return json.dumps(ff.tolist(), separators=(",", ":"))


def build_features(shots, round_coords=False):
    """One feature row per shot. round_coords=True rounds the shot and freeze-frame coordinates to whole
    numbers first (used only for the World Cup 2018 sensitivity check). Returns (features, mirrored shots)."""
    rows, flips = [], 0
    for r in shots.itertuples(index=False):
        x, y, ff = r.shot_x, r.shot_y, parse_ff(r.ff)
        if round_coords:
            x, y = float(np.round(x)), float(np.round(y))
            if ff is not None:
                ff[:, :2] = np.round(ff[:, :2])
        if ff is not None:    # coordinates should already point to x=120; mirror if the keeper is on the other side
            gk = ff[(ff[:, 2] == 0) & (ff[:, 4] == 1)]
            if len(gk) and gk[0, 0] < PITCH_X / 2:
                x, y, ff = mirror(x, y, ff)
                flips += 1
        d = freeze_frame_features(x, y, ff)
        d.update(shot_x=x, shot_y=y, distance=float(distance_to_goal(x, y)), angle=float(shot_angle(x, y)))
        rows.append(d)
    f = pd.DataFrame(rows, index=shots.index)

    out = shots[["match_id", "event_id", "competition_id", "season_id", "competition_label", "split", "goal"]].copy()
    out = pd.concat([out, f], axis=1)
    out["body_part"] = shots["body_part"].where(shots["body_part"].isin(["Right Foot", "Left Foot", "Head"]), "Other")
    out["technique"] = shots["technique"].fillna("Normal")
    out["shot_type"] = shots["shot_type"].fillna("Open Play")
    out["play_pattern"] = shots["play_pattern"].fillna("Other")
    for c in ["first_time", "under_pressure", "one_on_one", "open_goal", "follows_dribble",
              "follows_pass", "pass_through_ball", "pass_cross"]:
        out[c] = shots[c].astype(int)
    out["pass_length"] = shots["pass_length"].astype(float)
    out["pass_height"] = shots["pass_height"].fillna("None")
    out["prev_shot_outcome"] = shots["prev_shot_outcome"].fillna("None")
    out["time_since_prev_shot"] = shots["prev_shot_gap_s"].fillna(REBOUND_CAP).clip(upper=REBOUND_CAP)
    out["minute"] = shots["minute"]
    out["half"] = shots["period"]
    out["possession_duration"] = shots["possession_duration"].astype(float)
    out["statsbomb_xg"] = shots["statsbomb_xg"].astype(float)   # benchmark only
    out["xy_is_integer"] = ((shots["shot_x"] % 1 == 0) & (shots["shot_y"] % 1 == 0)).astype(int)
    return out, flips


def check_features(df):
    """Basic sanity checks. Stops the run if something is wrong."""
    checks = {
        "no_duplicate_events": bool(~df["event_id"].duplicated().any()),
        "target_is_0_or_1": bool(df["goal"].isin([0, 1]).all()),
        "shots_inside_pitch": bool(df["shot_x"].between(0, 120).all() and df["shot_y"].between(0, 80).all()),
        "median_shot_x_above_90": bool(df["shot_x"].median() > 90),
        "no_forbidden_columns_used": not any(f in FEATURES for f in ["statsbomb_xg", "outcome", "end_location", "team_id", "goal"]),
        "possession_duration_not_negative": bool((df["possession_duration"].dropna() >= 0).all()),
        "lane_obstruction_in_0_1": bool(df["lane_obstruction"].dropna().between(-1e-9, 1 + 1e-9).all()),
        "gk_coverage_in_0_1": bool(df["gk_coverage"].dropna().between(-1e-9, 1 + 1e-9).all()),
        "open_goal_fraction_in_0_1": bool(df["open_goal_fraction"].dropna().between(-1e-9, 1 + 1e-9).all()),
    }
    bad = [k for k, v in checks.items() if not v]
    assert not bad, f"checks failed: {bad}"
    return checks


# =============================================================================
# 5. Models and cross-validation
# =============================================================================
DIST_ANGLE = ["distance", "angle"]


def make_model(features, kind, params):
    """kind 'lr' = logistic regression, 'gb' = histogram gradient boosting.
    Numeric gaps are filled with the training median; ff_available / gk_visible flag where they happened."""
    num, binary, cat = split_by_kind(features)
    parts = []
    if num:
        steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
        if kind == "lr":
            steps.append(("scale", StandardScaler()))
        parts.append(("num", Pipeline(steps), num))
    if binary:
        parts.append(("bin", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True), binary))
    if cat:
        enc = (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30, sparse_output=False)
               if kind == "lr" else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan))
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                                       ("enc", enc)]), cat))
    prep = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)

    if kind == "lr":
        clf = LogisticRegression(solver="lbfgs", max_iter=5000, random_state=SEED, **params)
    else:
        mask = np.array([False] * (len(num) + len(binary)) + [True] * len(cat))
        clf = HistGradientBoostingClassifier(categorical_features=mask if mask.any() else None,
                                             early_stopping=False, random_state=SEED, **params)
    return Pipeline([("prep", prep), ("clf", clf)])


class ConstantRate:
    """Base-rate reference model: every shot gets the training goal rate."""
    def fit(self, X, y):
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.rate_)
        return np.column_stack([1 - p, p])


def assign_folds(dev):
    """5 folds, stratified by goal, all shots of a match in the same fold."""
    folds = np.full(len(dev), -1)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for k, (_, val) in enumerate(cv.split(dev, dev["goal"], groups=dev["match_id"])):
        folds[val] = k
    assert (folds >= 0).all()
    return folds


def candidates(kind):
    if kind == "lr":
        return [{"C": c} for c in LR_C_GRID]
    return list(ParameterSampler(GB_SPACE, n_iter=GB_N_CONFIGS, random_state=SEED))


def out_of_fold(dev, features, kind, params, folds):
    """Prediction for every dev shot from a model that never saw that shot's fold (match-grouped)."""
    oof = np.zeros(len(dev))
    y = dev["goal"].to_numpy()
    for k in range(N_SPLITS):
        tr, va = folds != k, folds == k
        model = (ConstantRate() if kind == "const" else make_model(features, kind, params)).fit(dev.loc[tr, features], y[tr])
        oof[va] = model.predict_proba(dev.loc[va, features])[:, 1]
    return oof


def cached_oof(name, dev, features, kind, params, folds):
    f = PROC / "cache" / f"oof_{name}.npy"
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        cached = np.load(f)
        if len(cached) == len(dev):
            return cached
        f.unlink()   # left over from a run on different data (e.g. --quick): recompute
    oof = out_of_fold(dev, features, kind, params, folds)
    np.save(f, oof)
    return oof


def tune(dev, exp, kind, folds):
    """Hyper-parameters with the lowest out-of-fold log loss. Development folds only, grouped by match."""
    feats = features_for(exp)
    y = dev["goal"].to_numpy()
    rows, best = [], None
    for i, params in enumerate(candidates(kind)):
        t0 = time.time()
        oof = cached_oof(f"tune_{kind}_{exp}_{i}", dev, feats, kind, params, folds)
        ll = log_loss(y, np.clip(oof, *CLIP))
        rows.append({"experiment": exp, "model": kind, "config": i, "params": json.dumps(params),
                     "cv_log_loss": ll, "seconds": round(time.time() - t0, 1)})
        log.info("%s-%s config %d %s -> log loss %.5f", kind, exp, i, params, ll)
        if best is None or ll < best[0]:
            best = (ll, params, oof)
    return best[1], pd.DataFrame(rows), best[2]


# =============================================================================
# 6. Calibration
# =============================================================================
def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class Calibrator:
    """Post-hoc calibration map learned from (raw prediction, outcome) pairs.
    'platt'  : sigmoid(a + b * logit(p))  (Platt scaling on the logit scale)
    'isotonic': non-decreasing step function."""
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        p = np.asarray(p, dtype=float)
        if self.method == "platt":
            self.m_ = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000).fit(logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.m_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        elif self.method != "none":
            raise ValueError(self.method)
        return self

    def __call__(self, q):
        q = np.asarray(q, dtype=float)
        if self.method == "platt":
            q = self.m_.predict_proba(logit(q).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            q = self.m_.predict(q)
        return np.clip(q, *CLIP)


def fit_calibrator(method, p, y):
    return Calibrator(method).fit(p, y)


# =============================================================================
# 7. Metrics and bootstrap
# =============================================================================
def clip(p):
    return np.clip(np.asarray(p, dtype=float), *CLIP)


def calibration_intercept(y, p, iters=50):
    """a in logit P(y=1) = a + logit(p) (slope fixed at 1). Below 0 = predictions too high on average."""
    y = np.asarray(y, float)
    offset = logit(clip(p))
    a = 0.0
    for _ in range(iters):
        with np.errstate(over="ignore"):
            s = 1 / (1 + np.exp(-(a + offset)))
        step = np.sum(y - s) / max(np.sum(s * (1 - s)), 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def calibration_slope(y, p):
    """b in logit P(y=1) = a + b * logit(p). Ideal 1; below 1 = predictions too extreme."""
    lp = logit(clip(p))
    if np.ptp(lp) < 1e-9:
        return float("nan")
    lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000).fit(lp.reshape(-1, 1), y)
    return float(lr.coef_[0, 0])


def fast_auc(y, p):
    y = np.asarray(y)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    if np.ptp(p) == 0:
        return 0.5
    from scipy.stats import rankdata
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def all_metrics(y, p):
    y = np.asarray(y)
    p = clip(p)
    return {"n": len(y), "goals": int(y.sum()), "total_xg": float(p.sum()),
            "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p), "roc_auc": fast_auc(y, p),
            "cal_intercept": calibration_intercept(y, p), "cal_slope": calibration_slope(y, p),
            "mean_pred": float(p.mean()), "obs_rate": float(y.mean()), "obs_over_exp": float(y.sum() / p.sum())}


def one_metric(name, y, p):
    if name == "log_loss":
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    if name == "brier":
        return float(np.mean((p - y) ** 2))
    if name == "obs_over_exp":
        return float(y.sum() / p.sum())
    return fast_auc(y, p)


def match_bootstrap(y, preds, groups, B, metrics=("log_loss", "brier", "roc_auc", "obs_over_exp"), diffs=()):
    """Resample whole MATCHES with replacement. preds = {name: probabilities}.
    diffs = [(a, b), ...] gives metric(a) - metric(b) on the same resamples (paired).
    Returns (table of 95% percentile intervals, table of paired differences)."""
    y = np.asarray(y)
    preds = {k: clip(v) for k, v in preds.items()}
    codes, _ = pd.factorize(np.asarray(groups))
    order = np.argsort(codes, kind="stable")
    match_rows = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    M = len(match_rows)
    rng = np.random.default_rng(SEED)
    need = set(preds) if not diffs else set(preds)
    point = {(m, k): one_metric(k, y, p) for m, p in preds.items() for k in metrics}
    draws = {key: [] for key in point}
    for _ in range(B):
        idx = np.concatenate([match_rows[i] for i in rng.integers(0, M, M)])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for m in need:
            pb = preds[m][idx]
            for k in metrics:
                draws[(m, k)].append(one_metric(k, yb, pb))
    ci = []
    for (m, k), v in draws.items():
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        ci.append({"model": m, "metric": k, "estimate": point[(m, k)], "ci_low": lo, "ci_high": hi, "B": len(v)})
    dd = []
    for a, b in diffs:
        for k in metrics:
            if k == "obs_over_exp":
                continue
            d = np.array(draws[(a, k)]) - np.array(draws[(b, k)])
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            better = np.mean(d >= 0) if k == "roc_auc" else np.mean(d <= 0)
            dd.append({"a": a, "b": b, "metric": k, "estimate": point[(a, k)] - point[(b, k)],
                       "ci_low": lo, "ci_high": hi, "share_a_better_or_equal": float(better)})
    return pd.DataFrame(ci), pd.DataFrame(dd)


def reliability_table(y, p, edges=REL_EDGES):
    """Fixed-width probability bins with the number of shots and goals in each, plus a Wilson 95% interval."""
    y, p = np.asarray(y), clip(p)
    b = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for k in range(len(edges) - 1):
        m = b == k
        n = int(m.sum())
        if n == 0:
            continue
        g = int(y[m].sum())
        ph = g / n
        z = 1.96
        den = 1 + z * z / n
        c = (ph + z * z / (2 * n)) / den
        h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
        rows.append({"bin": f"{edges[k]:.2f}-{edges[k + 1]:.2f}", "lo_edge": edges[k], "hi_edge": edges[k + 1],
                     "n": n, "goals": g, "mean_pred": float(p[m].mean()), "obs_rate": ph,
                     "obs_low": c - h, "obs_high": c + h})
    return pd.DataFrame(rows)


# =============================================================================
# 8. Pipeline stages
# =============================================================================
def logo_features(group):
    return [f for f in features_for("D") if FEATURES[f][0] != group]


def model_label(key):
    if key == "sb":
        return "StatsBomb xG"
    if key == "base":
        return "Base rate (constant)"
    if key == "lr_da":
        return "LR, distance + angle"
    if key.startswith("logo_"):
        _, k, g = key.split("_", 2)
        return f"{k.upper()} D minus {g.replace('_', '-')}"
    k, e, *rest = key.split("_")
    name = f"{k.upper()} {e}"
    if rest:
        name += {"fit": " (80% dev, raw)", "platt": " (80% dev + Platt)", "iso": " (80% dev + isotonic)"}[rest[0]]
    return name


def read_settings():
    f = RESULTS / "settings.json"
    return json.load(open(f)) if f.exists() else {}


def save_settings(s):
    json.dump(s, open(RESULTS / "settings.json", "w"), indent=2)


def stage_extract(quick=False):
    matches = matches_table()
    if quick:
        matches = matches.groupby("split", group_keys=False).head(12)
    matches.to_csv(PROC / "matches.csv", index=False)
    if not quick:
        single_team_seasons().to_csv(RESULTS / "single_team_seasons_excluded.csv", index=False)
    shots, meta, failed = extract_all(matches)
    if failed:
        raise RuntimeError(f"{len(failed)} matches failed to download: {failed[:10]}")
    shots.to_parquet(PROC / "shots_raw.parquet", index=False)
    meta.to_csv(PROC / "match_meta.csv", index=False)
    log.info("extracted %d shots from %d matches", len(shots), len(meta))


def stage_features():
    raw = pd.read_parquet(PROC / "shots_raw.parquet")
    matches = pd.read_csv(PROC / "matches.csv")
    meta = pd.read_csv(PROC / "match_meta.csv")

    # list of matches in each split (published with the code)
    SPLITS_DIR.mkdir(exist_ok=True)
    for split, g in matches.groupby("split"):
        g.drop(columns=["split"]).to_csv(SPLITS_DIR / f"{split}_matches.csv", index=False)

    shots, penalties, excl = clean_shots(raw)
    og = int(meta["own_goal_events"].sum())
    excl = pd.concat([excl, pd.DataFrame([{"step": "own-goal events (never Shot events; not in target)",
                                           "excluded": og, "remaining": np.nan}])])
    excl.to_csv(RESULTS / "exclusion_log.csv", index=False)

    feats, flips = build_features(shots)
    checks = check_features(feats)
    dev = feats["split"] == "dev"
    feats["fold"] = -1
    feats.loc[dev, "fold"] = assign_folds(feats[dev].reset_index(drop=True))
    feats.to_parquet(PROC / "shots_features.parquet", index=False)

    # new features mean old cross-validation results and fitted models no longer match: remove them
    import shutil
    shutil.rmtree(PROC / "cache", ignore_errors=True)
    for m in MODELS.glob("*.joblib"):
        m.unlink()

    pen_feats, _ = build_features(penalties)
    pen_feats[["match_id", "event_id", "competition_label", "split", "goal", "statsbomb_xg"]].to_parquet(
        PROC / "penalties.parquet", index=False)

    summary = pd.concat([matches.groupby(["split", "competition_label"]).size().rename("matches"),
                         matches.groupby(["split", "competition_label"])["data_version"].agg(lambda s: ",".join(sorted(set(map(str, s))))),
                         feats.groupby(["split", "competition_label"]).agg(
                             shots=("goal", "size"), goals=("goal", "sum"), ff_available=("ff_available", "mean"),
                             gk_visible=("gk_visible", "mean"), xy_integer_share=("xy_is_integer", "mean"))],
                        axis=1).reset_index()
    summary["goal_rate"] = summary["goals"] / summary["shots"]
    summary.to_csv(RESULTS / "split_summary.csv", index=False)

    # how many freeze-frame coordinates are whole numbers (data-version check for World Cup 2018)
    rows = []
    for label, g in raw.merge(feats[["event_id"]], on="event_id").groupby("competition_label"):
        coords = np.concatenate([parse_ff(s)[:, :2].ravel() for s in g["ff"].dropna()]) if g["ff"].notna().any() else np.array([])
        rows.append({"competition_label": label, "shots": len(g),
                     "shot_xy_integer_share": float(((g.shot_x % 1 == 0) & (g.shot_y % 1 == 0)).mean()),
                     "freeze_frame_coord_integer_share": float(np.mean(coords % 1 == 0)) if len(coords) else np.nan})
    pd.DataFrame(rows).to_csv(RESULTS / "coordinate_precision.csv", index=False)

    s = read_settings()
    s["validation"] = {"checks": checks, "mirrored_shots": flips,
                       "goalkeeper_visible_rate_dev": float(feats.loc[dev, "gk_visible"].mean()),
                       "freeze_frame_available_rate_dev": float(feats.loc[dev, "ff_available"].mean()),
                       "freeze_frame_available_rate_all": float(feats["ff_available"].mean())}
    save_settings(s)
    log.info("\n%s", summary.to_string())


def stage_train():
    f = pd.read_parquet(PROC / "shots_features.parquet")
    dev = f[f["split"] == "dev"].reset_index(drop=True)
    folds = dev["fold"].to_numpy()
    y = dev["goal"].to_numpy()
    s = read_settings()
    best = s.setdefault("best_params", {})
    MODELS.mkdir(exist_ok=True)
    oof = dev[["event_id", "match_id", "competition_label", "fold", "goal", "statsbomb_xg"]].copy()
    tuning = []

    # A-D for both models: tune on grouped dev folds, then refit on all dev data
    for kind in KINDS:
        for exp in EXPERIMENTS:
            key = f"{kind}_{exp}"
            params, table, o = tune(dev, exp, kind, folds)
            best[key] = params
            oof[key] = o
            tuning.append(table)
            path = MODELS / f"{key}.joblib"
            if not path.exists():
                joblib.dump(make_model(features_for(exp), kind, params).fit(dev[features_for(exp)], y), path)
    pd.concat(tuning).to_csv(RESULTS / "tuning_results.csv", index=False)

    # reference models: constant base rate and logistic regression on distance and angle only
    oof["base"] = cached_oof("base", dev, DIST_ANGLE, "const", {}, folds)
    joblib.dump(ConstantRate().fit(dev[DIST_ANGLE], y), MODELS / "base.joblib")
    best["lr_da"] = {"C": 1.0}
    oof["lr_da"] = cached_oof("lr_da", dev, DIST_ANGLE, "lr", best["lr_da"], folds)
    joblib.dump(make_model(DIST_ANGLE, "lr", best["lr_da"]).fit(dev[DIST_ANGLE], y), MODELS / "lr_da.joblib")

    # leave-one-group-out: all features minus one group, with the experiment-D hyper-parameters
    for kind in KINDS:
        for g in LOGO_GROUPS:
            key = f"logo_{kind}_{g}"
            feats = logo_features(g)
            oof[key] = cached_oof(key, dev, feats, kind, best[f"{kind}_D"], folds)
            path = MODELS / f"{key}.joblib"
            if not path.exists():
                joblib.dump(make_model(feats, kind, best[f"{kind}_D"]).fit(dev[feats], y), path)

    # calibration: fit the D model on 4 of the 5 grouped folds, learn Platt / isotonic maps on the 5th
    cal_rows = []
    for kind in KINDS:
        tr, ca = folds != CAL_FOLD, folds == CAL_FOLD
        feats = features_for("D")
        m = make_model(feats, kind, best[f"{kind}_D"]).fit(dev.loc[tr, feats], y[tr])
        p_cal = m.predict_proba(dev.loc[ca, feats])[:, 1]
        bundle = {"model": m, "platt": fit_calibrator("platt", p_cal, y[ca]),
                  "isotonic": fit_calibrator("isotonic", p_cal, y[ca])}
        joblib.dump(bundle, MODELS / f"{kind}_D_calibrated.joblib")
        cal_rows.append({"model": kind, "fit_matches": int(dev.loc[tr, "match_id"].nunique()), "fit_shots": int(tr.sum()),
                         "cal_matches": int(dev.loc[ca, "match_id"].nunique()), "cal_shots": int(ca.sum()),
                         "cal_goals": int(y[ca].sum()),
                         "platt_a": float(bundle["platt"].m_.intercept_[0]), "platt_b": float(bundle["platt"].m_.coef_[0, 0])})
    pd.DataFrame(cal_rows).to_csv(RESULTS / "calibration_setup.csv", index=False)

    oof.to_parquet(PROC / "oof_predictions.parquet", index=False)
    save_settings(s)


MAIN_KEYS = [f"{k}_{e}" for k in KINDS for e in EXPERIMENTS] + ["base", "lr_da", "sb"]
CAL_KEYS = [f"{k}_D_{c}" for k in KINDS for c in ["fit", "platt", "iso"]]
LOGO_KEYS = [f"logo_{k}_{g}" for k in KINDS for g in LOGO_GROUPS]


def predict_all(data):
    out = data[["event_id", "match_id", "competition_label", "split", "goal", "statsbomb_xg"]].copy()
    out["sb"] = data["statsbomb_xg"].to_numpy()
    for kind in KINDS:
        for exp in EXPERIMENTS:
            out[f"{kind}_{exp}"] = joblib.load(MODELS / f"{kind}_{exp}.joblib").predict_proba(data[features_for(exp)])[:, 1]
        for g in LOGO_GROUPS:
            key = f"logo_{kind}_{g}"
            out[key] = joblib.load(MODELS / f"{key}.joblib").predict_proba(data[logo_features(g)])[:, 1]
        b = joblib.load(MODELS / f"{kind}_D_calibrated.joblib")
        raw = b["model"].predict_proba(data[features_for("D")])[:, 1]
        out[f"{kind}_D_fit"] = clip(raw)
        out[f"{kind}_D_platt"] = b["platt"](raw)
        out[f"{kind}_D_iso"] = b["isotonic"](raw)
    out["base"] = joblib.load(MODELS / "base.joblib").predict_proba(data[DIST_ANGLE])[:, 1]
    out["lr_da"] = joblib.load(MODELS / "lr_da.joblib").predict_proba(data[DIST_ANGLE])[:, 1]
    return out


def eval_sets(pred):
    """Ordered list of (name, group, mask)."""
    sets = [("Held-out men's tournaments (pooled)", "test", pred.split == "test")]
    for c in sorted(pred.loc[pred.split == "test", "competition_label"].unique()):
        sets.append((SHORT.get(c, c), "test", pred.competition_label == c))
    sets.append(("WC 2018 (older data version)", "wc2018", pred.split == "wc2018"))
    sets.append(("ISL 2021/22", "isl", pred.split == "isl"))
    sets.append(("Women's tournaments (pooled)", "women", pred.split == "women"))
    for c in sorted(pred.loc[pred.split == "women", "competition_label"].unique()):
        sets.append((SHORT.get(c, c), "women", pred.competition_label == c))
    return [(n, g, m.to_numpy()) for n, g, m in sets if m.any()]


def diff_pairs(logo=False):
    pairs = []
    for k in KINDS:
        pairs += [(f"{k}_B", f"{k}_A"), (f"{k}_C", f"{k}_B"), (f"{k}_D", f"{k}_C"), (f"{k}_D", f"{k}_A"),
                  (f"{k}_D", "sb"), (f"{k}_D", "lr_da"), (f"{k}_D_platt", f"{k}_D_fit"), (f"{k}_D_iso", f"{k}_D_fit")]
    pairs += [(f"gb_{e}", f"lr_{e}") for e in EXPERIMENTS] + [("lr_da", "base")]
    if logo:
        pairs += [(f"logo_{k}_{g}", f"{k}_D") for k in KINDS for g in LOGO_GROUPS]
    return pairs


def _boot_one(name, group, d, B, logo):
    keys = MAIN_KEYS + CAL_KEYS + (LOGO_KEYS if logo else [])
    ci, dd = match_bootstrap(d["goal"], {k: d[k].to_numpy() for k in keys}, d["match_id"], B, diffs=diff_pairs(logo))
    for t in (ci, dd):
        t.insert(0, "group", group)
        t.insert(0, "set", name)
    return ci, dd


def stage_evaluate():
    from joblib import Parallel, delayed
    f = pd.read_parquet(PROC / "shots_features.parquet")
    s = read_settings()
    oof = pd.read_parquet(PROC / "oof_predictions.parquet")

    # experiment selection by development cross-validation only
    sel = {}
    for kind in KINDS:
        ll = {e: log_loss(oof.goal, clip(oof[f"{kind}_{e}"])) for e in EXPERIMENTS}
        sel[kind] = min(ll, key=ll.get)
    s["selection_by_dev_cv"] = sel
    save_settings(s)

    test = f[f["split"] != "dev"].reset_index(drop=True)
    assert not set(test["match_id"]) & set(f.loc[f["split"] == "dev", "match_id"]), "same match in dev and test!"
    pred = predict_all(test)
    pred.to_parquet(PROC / "test_predictions.parquet", index=False)

    sets = eval_sets(pred)
    rows = []
    for name, group, m in sets:
        d = pred[m]
        for k in MAIN_KEYS + CAL_KEYS + LOGO_KEYS:
            rows.append({"set": name, "group": group, "model": k, "label": model_label(k), **all_metrics(d.goal, d[k])})
    dev_rows = []
    for k in [c for c in oof.columns if c in MAIN_KEYS + LOGO_KEYS or c == "sb"] + ["statsbomb_xg"]:
        if k in oof:
            dev_rows.append({"set": "Development (5-fold grouped CV)", "group": "dev", "model": "sb" if k == "statsbomb_xg" else k,
                             "label": model_label("sb" if k == "statsbomb_xg" else k), **all_metrics(oof.goal, oof[k])})
    for label, g in oof.groupby("competition_label"):
        for k in ["gb_D", "lr_D", "statsbomb_xg"]:
            dev_rows.append({"set": SHORT.get(label, label) + " (dev CV)", "group": "dev", "model": "sb" if k == "statsbomb_xg" else k,
                             "label": model_label("sb" if k == "statsbomb_xg" else k), **all_metrics(g.goal, g[k])})
    pd.DataFrame(rows + dev_rows).to_csv(RESULTS / "metrics_all.csv", index=False)

    # match-level bootstrap: intervals and paired differences on every evaluation set
    jobs = [(name, group, pred[m], BOOT_TEST if i == 0 else BOOT_SMALL, i == 0) for i, (name, group, m) in enumerate(sets)]
    out = Parallel(n_jobs=2)(delayed(_boot_one)(*j) for j in jobs)
    oof2 = oof.rename(columns={"statsbomb_xg": "sb_dev"}).assign(sb=oof["statsbomb_xg"])
    dev_keys = [f"{k}_{e}" for k in KINDS for e in EXPERIMENTS] + ["base", "lr_da", "sb"] + LOGO_KEYS
    dev_pairs = [p for p in diff_pairs(logo=True) if p[0] in dev_keys and p[1] in dev_keys]
    ci, dd = match_bootstrap(oof2.goal, {k: oof2[k].to_numpy() for k in dev_keys}, oof2.match_id, BOOT_DEV, diffs=dev_pairs)
    for t in (ci, dd):
        t.insert(0, "group", "dev")
        t.insert(0, "set", "Development (5-fold grouped CV)")
    pd.concat([o[0] for o in out] + [ci], ignore_index=True).to_csv(RESULTS / "bootstrap_intervals.csv", index=False)
    pd.concat([o[1] for o in out] + [dd], ignore_index=True).to_csv(RESULTS / "bootstrap_differences.csv", index=False)

    # reliability tables with per-bin counts
    rel = []
    for name, group, m in sets:
        if not (name.endswith("(pooled)") or group in ("wc2018", "isl")):
            continue
        d = pred[m]
        for k in ["gb_D", "lr_D", "gb_D_fit", "gb_D_platt", "gb_D_iso", "lr_D_fit", "lr_D_platt", "lr_D_iso", "gb_A", "lr_A", "sb"]:
            t = reliability_table(d.goal, d[k])
            t.insert(0, "model", k)
            t.insert(0, "set", name)
            rel.append(t)
    pd.concat(rel).to_csv(RESULTS / "reliability_bins.csv", index=False)

    # sensitivity: round modern test coordinates to whole numbers (what World Cup 2018 looks like) and re-predict
    raw = pd.read_parquet(PROC / "shots_raw.parquet")
    t_raw = raw[raw.event_id.isin(test.loc[test.split == "test", "event_id"])].copy()
    t_raw["goal"] = (t_raw["outcome"] == "Goal").astype(int)
    t_round, _ = build_features(t_raw.reset_index(drop=True), round_coords=True)
    t_orig = test[test.split == "test"].set_index("event_id").loc[t_round.event_id].reset_index()
    rr = []
    for kind in KINDS:
        for exp in ["A", "D"]:
            mdl = joblib.load(MODELS / f"{kind}_{exp}.joblib")
            p0 = mdl.predict_proba(t_orig[features_for(exp)])[:, 1]
            p1 = mdl.predict_proba(t_round[features_for(exp)])[:, 1]
            a0, a1 = all_metrics(t_orig.goal, p0), all_metrics(t_round.goal, p1)
            dp = np.abs(p1 - p0)
            rr.append({"model": f"{kind}_{exp}", "shots": len(p0), "log_loss_original": a0["log_loss"], "log_loss_rounded": a1["log_loss"],
                       "auc_original": a0["roc_auc"], "auc_rounded": a1["roc_auc"], "mean_pred_original": a0["mean_pred"],
                       "mean_pred_rounded": a1["mean_pred"], "mean_abs_change": float(dp.mean()),
                       "p95_abs_change": float(np.percentile(dp, 95)), "max_abs_change": float(dp.max()),
                       "share_change_over_0.02": float(np.mean(dp > 0.02))})
    # which part matters: round only the shot location, or only the freeze-frame
    t_shot = t_raw.reset_index(drop=True).assign(shot_x=lambda d: d.shot_x.round(), shot_y=lambda d: d.shot_y.round())
    t_ff = t_raw.reset_index(drop=True).assign(ff=lambda d: d.ff.map(round_freeze_frame))
    f_shot, _ = build_features(t_shot)
    f_ff, _ = build_features(t_ff)
    for kind in KINDS:
        mdl = joblib.load(MODELS / f"{kind}_D.joblib")
        for lab, data in [("shot location only", f_shot), ("freeze-frame only", f_ff)]:
            rr.append({"model": f"{kind}_D ({lab})", "shots": len(data),
                       "log_loss_original": [r for r in rr if r["model"] == f"{kind}_D"][0]["log_loss_original"],
                       "log_loss_rounded": log_loss(data.goal, clip(mdl.predict_proba(data[features_for("D")])[:, 1]))})
    pd.DataFrame(rr).to_csv(RESULTS / "rounding_check.csv", index=False)
    frows = []
    for c in ["distance", "angle", "gk_dist_shooter", "nearest_def_dist", "gk_coverage", "gk_line_offset",
              "n_def_in_lane", "lane_obstruction", "open_goal_fraction"]:
        a, b = np.nan_to_num(t_orig[c].to_numpy()), np.nan_to_num(t_round[c].to_numpy())
        frows.append({"feature": c, "mean_abs_change": float(np.mean(np.abs(a - b))), "mean_abs_value": float(np.mean(np.abs(a))),
                      "correlation_original_vs_rounded": float(np.corrcoef(a, b)[0, 1])})
    pd.DataFrame(frows).to_csv(RESULTS / "rounding_features.csv", index=False)

    # penalties (not modelled): constant development conversion rate versus StatsBomb xG
    pen = pd.read_parquet(PROC / "penalties.parquet")
    rate = pen.loc[pen.split == "dev", "goal"].mean()
    prow = []
    for split, g in pen.groupby("split"):
        for name, p in [("constant dev rate", np.full(len(g), rate)), ("StatsBomb xG", g["statsbomb_xg"].values)]:
            p = clip(p)
            prow.append({"split": split, "model": name, "n": len(g), "goals": int(g.goal.sum()), "obs_rate": g.goal.mean(),
                         "mean_pred": float(p.mean()), "log_loss": one_metric("log_loss", g.goal.values, p),
                         "brier": one_metric("brier", g.goal.values, p)})
    pd.DataFrame(prow).to_csv(RESULTS / "penalty_metrics.csv", index=False)
    log.info("evaluation done")


# =============================================================================
# 8b. Independence checks and latency (hardware + quality-vs-latency curve)
# =============================================================================
def hardware_string():
    import platform
    cpu = platform.processor() or platform.machine()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{cpu}, {os.cpu_count()} logical CPU(s), {platform.system()}, Python {platform.python_version()}, no GPU"


def stage_latency():
    """Time feature extraction and prediction, and trace log loss against latency for GB with fewer trees.
    Also records the independence checks between training and test data. Timing uses ONE CPU thread."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        _stage_latency()


def _stage_latency():
    import sklearn
    f = pd.read_parquet(PROC / "shots_features.parquet")
    raw = pd.read_parquet(PROC / "shots_raw.parquet")
    dev = f[f.split == "dev"].reset_index(drop=True)
    test = f[f.split == "test"].reset_index(drop=True)
    s = read_settings()

    # ---- independence checks
    nondev = f[f.split != "dev"]
    calib = pd.read_csv(RESULTS / "calibration_setup.csv")
    checks = {
        "matches_in_both_dev_and_any_test_set": int(len(set(dev.match_id) & set(nondev.match_id))),
        "shot_events_in_both": int(len(set(dev.event_id) & set(nondev.event_id))),
        "competition_seasons_in_both": int(len(set(dev.competition_label) & set(nondev.competition_label))),
        "calibrators_fitted_on": "held-aside development fold only (%d dev matches)" % int(calib.cal_matches.iloc[0]),
        "hyperparameters_tuned_on": "development folds only, grouped by match",
        "evaluation_target": "actual goals from the event outcome (never a model output)",
        "statsbomb_xg_role": "competing predictor scored against actual goals; never a target or a feature",
    }
    json.dump(checks, open(RESULTS / "independence_checks.json", "w"), indent=2)
    assert checks["matches_in_both_dev_and_any_test_set"] == 0 and checks["shot_events_in_both"] == 0

    # ---- latency
    def best_of(fn, repeats):
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))

    t_raw = raw[raw.event_id.isin(test.event_id)].reset_index(drop=True)
    t_raw["goal"] = (t_raw.outcome == "Goal").astype(int)
    feat_batch = best_of(lambda: build_features(t_raw), 3) / len(t_raw) * 1000
    one = t_raw.iloc[[0]]
    feat_single = best_of(lambda: build_features(one), 200) * 1000

    rows = []

    sample = t_raw.sample(n=min(600, len(t_raw)), random_state=SEED).reset_index(drop=True)

    def end_to_end(model, feats):
        """Raw shot event -> features -> xG, one shot at a time, for 600 different test shots."""
        import gc
        for i in range(30):                       # warm-up
            model.predict_proba(build_features(sample.iloc[[i]])[0][feats])
        gc.disable()
        ts = []
        for i in range(len(sample)):
            row = sample.iloc[[i]]
            t0 = time.perf_counter()
            fr, _ = build_features(row)
            model.predict_proba(fr[feats])
            ts.append((time.perf_counter() - t0) * 1000)
        gc.enable()
        return np.percentile(ts, [50, 95, 99])

    def measure(name, model, feats, n_trees=None):
        X = test[feats]
        p = model.predict_proba(X)[:, 1]
        x1 = X.iloc[[0]]
        p50, p95, p99 = end_to_end(model, feats)
        rows.append({"model": name, "trees": n_trees, "test_log_loss": log_loss(test.goal, clip(p)),
                     "test_auc": fast_auc(test.goal.values, p),
                     "predict_ms_per_shot_batch": best_of(lambda: model.predict_proba(X), 5) / len(X) * 1000,
                     "predict_ms_single_shot": best_of(lambda: model.predict_proba(x1), 200) * 1000,
                     "e2e_ms_p50": p50, "e2e_ms_p95": p95, "e2e_ms_p99": p99})

    for key, feats in [("lr_da", DIST_ANGLE), ("lr_A", features_for("A")), ("lr_D", features_for("D")),
                       ("gb_A", features_for("A"))]:
        measure(key, joblib.load(MODELS / f"{key}.joblib"), feats)
    params = dict(s["best_params"]["gb_D"])
    for n in [25, 50, 100, 200, 400, params["max_iter"]]:
        if n == params["max_iter"]:
            m = joblib.load(MODELS / "gb_D.joblib")
        else:
            m = make_model(features_for("D"), "gb", {**params, "max_iter": n}).fit(dev[features_for("D")], dev.goal)
        measure("gb_D" if n == params["max_iter"] else f"gb_D_{n}trees", m, features_for("D"), n)
    lat = pd.DataFrame(rows)
    lat["feature_ms_per_shot_batch"] = feat_batch
    lat["feature_ms_single_shot"] = feat_single
    lat["total_ms_single_shot"] = lat.predict_ms_single_shot + feat_single
    lat.to_csv(RESULTS / "latency.csv", index=False)
    s["hardware"] = hardware_string()
    s["sklearn_version"] = sklearn.__version__
    save_settings(s)
    log.info("\n%s", lat.round(4).to_string())


def fig_latency():
    lat = pd.read_csv(RESULTS / "latency.csv")
    lat["batch_ms"] = lat.feature_ms_per_shot_batch + lat.predict_ms_per_shot_batch
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    g = lat[lat.model.str.startswith("gb_D")].sort_values("trees")
    ax.plot(g.batch_ms, g.test_log_loss, "o-", color=COLORS["gb"], ms=3.5, lw=1, label="GB D, 25 to 600 trees")
    for r in g.itertuples():
        ax.annotate(f"{int(r.trees)}", (r.batch_ms, r.test_log_loss), (-14, 4) if r.trees == 400 else (3, 3),
                    textcoords="offset points", fontsize=6)
    for key, lab, c, mk in [("lr_D", "LR D", COLORS["lr"], "s"), ("lr_A", "LR A", COLORS["lr"], "^"),
                            ("gb_A", "GB A", COLORS["gb"], "^"), ("lr_da", "distance + angle", COLORS["lr_da"], "D")]:
        r = lat[lat.model == key].iloc[0]
        ax.scatter(r.batch_ms, r.test_log_loss, marker=mk, color=c, s=22, label=lab, zorder=3)
    ax.set_xlabel("Compute per shot in a batch (ms)", fontsize=7.5)
    ax.set_ylabel("Test log loss (lower is better)", fontsize=7.5)
    ax.set_title("(a) Quality against latency", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, loc="upper right")
    ax = axes[1]
    keys = [("lr_da", "dist+angle"), ("lr_D", "LR D"), ("gb_D", "GB D")]
    x = np.arange(len(keys))
    for j, (q, c) in enumerate([("e2e_ms_p50", "#9ecae1"), ("e2e_ms_p95", "#4292c6"), ("e2e_ms_p99", "#08519c")]):
        v = [lat.loc[lat.model == k, q].iloc[0] for k, _ in keys]
        ax.bar(x + (j - 1) * 0.26, v, 0.25, color=c, label=q.split("_")[-1])
        for xi, vi in zip(x + (j - 1) * 0.26, v):
            ax.text(xi, vi + 1.5, f"{vi:.1f}", ha="center", fontsize=5.5, rotation=90, va="bottom")
    ax.axhline(100, color="#C44E52", ls="--", lw=1)
    ax.text(2.45, 102, "budget 100 ms", color="#C44E52", fontsize=6.5, va="bottom", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in keys], fontsize=7)
    ax.set_ylim(0, 115)
    ax.set_ylabel("One shot, event to xG (ms)", fontsize=7.5)
    ax.set_title("(b) Single-shot latency percentiles", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, loc="upper left", bbox_to_anchor=(0.0, 0.78), ncol=3, frameon=False)
    save_fig(fig, "fig_latency.png")


# =============================================================================
# 9. Figures
# =============================================================================
COLORS = {"lr": "#4C72B0", "gb": "#DD8452", "sb": "#55A868", "base": "#999999", "lr_da": "#8172B2"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
POOLED = "Held-out men's tournaments (pooled)"


def _err(s):
    return [np.clip(s.estimate - s.ci_low, 0, None), np.clip(s.ci_high - s.estimate, 0, None)]


def _err1(r):
    return [[max(r.estimate - r.ci_low, 0)], [max(r.ci_high - r.estimate, 0)]]


def save_fig(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=220)
    plt.close(fig)


def fig_ablation():
    ci = pd.read_csv(RESULTS / "bootstrap_intervals.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, sname, title in [(axes[0], "Development (5-fold grouped CV)", "Development (grouped CV)"),
                             (axes[1], POOLED, "Held-out men's tournaments")]:
        d = ci[(ci.set == sname) & (ci.metric == "log_loss")].set_index("model")
        for j, kind in enumerate(KINDS):
            s = d.loc[[f"{kind}_{e}" for e in EXPERIMENTS]]
            xx = np.arange(4) + (j - 0.5) * 0.25
            ax.errorbar(xx, s.estimate, yerr=_err(s), fmt="o", ms=4,
                        color=COLORS[kind], capsize=2, lw=0.9, label=KIND_NAMES[kind])
        for k, ls in [("sb", "--"), ("lr_da", ":")]:
            ax.axhline(d.loc[k, "estimate"], color=COLORS[k], ls=ls, lw=1.1, label=model_label(k))
        ax.set_xticks(range(4))
        ax.set_xticklabels([EXP_LABELS[e].replace(": ", ":\n") for e in EXPERIMENTS], fontsize=7)
        ax.set_title(f"{title}  (base rate {d.loc['base', 'estimate']:.3f})", fontsize=8.5)
        ax.set_ylabel("Log loss (lower is better)")
        ax.set_xlim(-0.5, 3.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig_ablation.png", dpi=220)
    plt.close(fig)


def fig_differences():
    dd = pd.read_csv(RESULTS / "bootstrap_differences.csv")
    d = dd[(dd.set == POOLED) & (dd.metric == "log_loss")].set_index(["a", "b"])
    items = [(("gb_B", "gb_A"), "GB: B minus A (freeze-frame)"), (("lr_B", "lr_A"), "LR: B minus A (freeze-frame)"),
             (("gb_C", "gb_B"), "GB: C minus B (passing)"), (("lr_C", "lr_B"), "LR: C minus B (passing)"),
             (("gb_D", "gb_C"), "GB: D minus C (rebound, match)"), (("lr_D", "lr_C"), "LR: D minus C (rebound, match)"),
             (("gb_D", "lr_D"), "GB D minus LR D"), (("gb_D", "sb"), "GB D minus StatsBomb"), (("lr_D", "sb"), "LR D minus StatsBomb"),
             (("gb_D", "lr_da"), "GB D minus distance+angle LR"), (("lr_D", "lr_da"), "LR D minus distance+angle LR")]
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    for i, (k, lab) in enumerate(items):
        r = d.loc[k]
        sig = r.ci_high < 0 or r.ci_low > 0
        ax.errorbar(r.estimate, i, xerr=_err1(r), fmt="o", ms=3.5,
                    color="#C44E52" if sig else "#555", capsize=2, lw=0.9)
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([lab for _, lab in items], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in log loss (negative = first is better)", fontsize=8)
    save_fig(fig, "fig_differences.png")


def fig_ff_gain_by_set():
    dd = pd.read_csv(RESULTS / "bootstrap_differences.csv")
    d = dd[(dd.metric == "log_loss") & (dd.set != "Development (5-fold grouped CV)")]
    order = [s for s in dict.fromkeys(d.set)]
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    for j, kind in enumerate(KINDS):
        s = d[(d.a == f"{kind}_B") & (d.b == f"{kind}_A")].set_index("set").loc[order]
        yy = np.arange(len(order)) + (j - 0.5) * 0.3
        ax.errorbar(s.estimate, yy, xerr=_err(s), fmt="o", ms=3,
                    color=COLORS[kind], capsize=1.5, lw=0.8, label=KIND_NAMES[kind])
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Log loss, B minus A (below 0 = helps)", fontsize=7.5)
    ax.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)
    save_fig(fig, "fig_ff_gain_by_set.png")


def fig_logo():
    dd = pd.read_csv(RESULTS / "bootstrap_differences.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, sname, title in [(axes[0], "Development (5-fold grouped CV)", "Development (grouped CV)"),
                             (axes[1], POOLED, "Held-out men's tournaments")]:
        d = dd[(dd.set == sname) & (dd.metric == "log_loss")]
        for j, kind in enumerate(KINDS):
            s = d[d.a.isin([f"logo_{kind}_{g}" for g in LOGO_GROUPS]) & (d.b == f"{kind}_D")].set_index("a").loc[
                [f"logo_{kind}_{g}" for g in LOGO_GROUPS]]
            yy = np.arange(len(LOGO_GROUPS)) + (j - 0.5) * 0.36
            ax.barh(yy, s.estimate, 0.34, color=COLORS[kind], label=KIND_NAMES[kind],
                    xerr=_err(s), error_kw={"lw": 0.7, "capsize": 1.5})
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Rise in log loss when the group is removed", fontsize=8)
    axes[0].set_yticks(range(len(LOGO_GROUPS)))
    axes[0].set_yticklabels([g.replace("_", "-") for g in LOGO_GROUPS])
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7, loc="lower right")
    save_fig(fig, "fig_logo.png")


def fig_reliability():
    rel = pd.read_csv(RESULTS / "reliability_bins.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
    for col_i, kind in enumerate(KINDS):
        ax, axc = axes[0, col_i], axes[1, col_i]
        d = rel[rel.set == POOLED]
        for k, lab, c, mk in [(f"{kind}_D_fit", "raw (80% dev)", "#444444", "o"), (f"{kind}_D_platt", "Platt", "#C44E52", "s"),
                              (f"{kind}_D_iso", "isotonic", "#8172B2", "^"), ("sb", "StatsBomb xG", COLORS["sb"], "D")]:
            s = d[d.model == k]
            ax.errorbar(s.mean_pred, s.obs_rate, yerr=[np.clip(s.obs_rate - s.obs_low, 0, None), np.clip(s.obs_high - s.obs_rate, 0, None)], marker=mk, ms=3.5,
                        lw=0.9, capsize=1.5, color=c, label=lab, alpha=0.9)
        ax.plot([0, 0.8], [0, 0.8], "k:", lw=0.7)
        ax.set(xlim=(0, 0.8), ylim=(0, 0.85), ylabel="Observed goal rate")
        ax.set_title(f"{KIND_NAMES[kind]} (D), held-out men's", fontsize=9)
        ax.legend(fontsize=6.5, loc="upper left")
        raw = d[d.model == f"{kind}_D_fit"]
        axc.bar((raw.lo_edge + raw.hi_edge) / 2, raw.n, width=(raw.hi_edge - raw.lo_edge) * 0.9, color="#bbbbbb", ec="#777")
        for _, r in raw.iterrows():
            if r.hi_edge - r.lo_edge >= 0.05:
                axc.text((r.lo_edge + r.hi_edge) / 2, r.n * 1.15, f"{int(r.n)}", ha="center", fontsize=6)
        axc.set_yscale("log")
        axc.set_ylim(10, 8000)
        axc.set(xlabel="Predicted xG (bins: 0, .02, .05, .10, .15, .25, .40, .60, 1)", ylabel="Shots")
    save_fig(fig, "fig_reliability.png")


def fig_total_xg():
    ci = pd.read_csv(RESULTS / "bootstrap_intervals.csv")
    d = ci[(ci.metric == "obs_over_exp") & (ci.set != "Development (5-fold grouped CV)")]
    order = list(dict.fromkeys(d.set))
    fig, ax = plt.subplots(figsize=(4.2, 3.9))
    for j, (k, lab) in enumerate([("gb_D", "GB D"), ("lr_D", "LR D"), ("gb_D_platt", "GB D + Platt"), ("sb", "StatsBomb xG")]):
        s = d[d.model == k].set_index("set").loc[order]
        yy = np.arange(len(order)) + (j - 1.5) * 0.18
        ax.errorbar(s.estimate, yy, xerr=_err(s), fmt="o", ms=2.8, lw=0.7,
                    capsize=1, color=[COLORS["gb"], COLORS["lr"], "#C44E52", COLORS["sb"]][j], label=lab)
    ax.axvline(1, color="k", lw=0.7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Actual goals / total xG (1 = perfect)", fontsize=8)
    ax.legend(fontsize=6.5, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=4, frameon=False, handletextpad=0.2, columnspacing=0.8)
    save_fig(fig, "fig_total_xg.png")


def fig_geometry():
    feats = pd.read_parquet(PROC / "shots_features.parquet")
    raw = pd.read_parquet(PROC / "shots_raw.parquet")[["event_id", "ff"]]
    d = feats[(feats.split == "dev") & (feats.gk_visible == 1) & feats.distance.between(11, 16)
              & feats.lane_obstruction.between(0.35, 0.7) & (feats.n_def_visible >= 8)
              & (feats.shot_type == "Open Play") & (feats.gk_x > 100)].merge(raw, on="event_id")
    r = d.sort_values("event_id").iloc[min(3, len(d) - 1)]
    ff = parse_ff(r.ff)
    x, y = r.shot_x, r.shot_y
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.add_patch(Rectangle((102, 18), 18, 44, fill=False, ec="#888"))
    ax.add_patch(Rectangle((114, 30), 6, 20, fill=False, ec="#888"))
    ax.plot([120, 120], [36, 44], color="k", lw=4)
    ax.add_patch(Polygon([[x, y], [120, 36], [120, 44]], closed=True, fc="#FFD27F", ec="#E69F00", alpha=0.45))
    for px, py, teammate, _, keeper in ff:
        if teammate:
            ax.scatter(px, py, c="#4C72B0", s=22, zorder=3)
        elif keeper:
            ax.scatter(px, py, c="#C44E52", marker="s", s=30, zorder=4)
            ax.add_patch(Circle((px, py), GK_RADIUS, fc="none", ec="#C44E52"))
        else:
            ax.scatter(px, py, c="#8C564B", s=22, zorder=3)
            ax.add_patch(Circle((px, py), DEF_RADIUS, fc="none", ec="#8C564B"))
    ax.scatter(x, y, c="k", marker="*", s=110, zorder=5)
    ax.scatter([], [], c="#4C72B0", s=22, label="teammate")
    ax.scatter([], [], c="#8C564B", s=22, label="defender")
    ax.scatter([], [], c="#C44E52", marker="s", s=30, label="goalkeeper")
    ax.scatter([], [], c="k", marker="*", s=60, label="shooter")
    ax.set(xlim=(88, 121), ylim=(18, 62), aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=6.5, loc="lower left")
    text = (f"distance {r.distance:.1f}, angle {math.degrees(r.angle):.0f} deg\n"
            f"GK coverage {r.gk_coverage:.2f}, lane obstruction {r.lane_obstruction:.2f}\n"
            f"open-goal fraction {r.open_goal_fraction:.2f}")
    ax.text(89, 61, text, fontsize=6.5, va="top", bbox=dict(fc="white", ec="#ccc"))
    save_fig(fig, "fig_geometry_example.png")


# ---------- extra explanatory figures ----------
def _half_pitch(ax, x0=60):
    ax.add_patch(Rectangle((x0, 0), 120 - x0, 80, fill=False, ec="#999", lw=0.8))
    ax.add_patch(Rectangle((102, 18), 18, 44, fill=False, ec="#999", lw=0.8))
    ax.add_patch(Rectangle((114, 30), 6, 20, fill=False, ec="#999", lw=0.8))
    ax.plot([120, 120], [36, 44], color="k", lw=3)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 1.25))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    steps = [("StatsBomb data", "2,124 matches"), ("Extract", "1 row per shot\n+ freeze-frame"),
             ("Clean", "drop shoot-outs,\npenalties"), ("Features", "41 features,\n5 groups"),
             ("Train", "LR + GB, grouped\nCV on dev only"), ("Calibrate", "Platt / isotonic,\nheld-aside fold"),
             ("Evaluate", "unseen tournaments,\nmatch bootstrap")]
    n = len(steps); gap = 0.02; w = (1 - gap * (n - 1) - 0.01) / n
    for i, (t, sub) in enumerate(steps):
        x = 0.005 + i * (w + gap)
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, 0.06), w, 0.88, boxstyle="round,pad=0,rounding_size=0.02",
                     fc=["#E8EEF7", "#FDEBD9"][i % 2], ec="#555", lw=0.8))
        ax.text(x + w / 2, 0.70, t, ha="center", va="center", fontsize=7.3, weight="bold")
        ax.text(x + w / 2, 0.33, sub, ha="center", va="center", fontsize=6.0, color="#333")
        if i < n - 1:
            ax.annotate("", xy=(x + w + gap, 0.5), xytext=(x + w, 0.5), arrowprops=dict(arrowstyle="->", lw=0.9))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig_pipeline.png", dpi=220)
    plt.close(fig)


def fig_data_overview():
    s = pd.read_csv(RESULTS / "split_summary.csv")
    order = {"dev": 0, "test": 1, "wc2018": 2, "isl": 3, "women": 4}
    s = s.assign(o=s.split.map(order)).sort_values(["o", "competition_label"])
    cols = {"dev": "#4C72B0", "test": "#DD8452", "wc2018": "#937860", "isl": "#8172B2", "women": "#55A868"}
    names = {"dev": "development (training)", "test": "main test", "wc2018": "WC 2018 (separate)",
             "isl": "ISL (extra test)", "women": "women's (transfer)"}
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    y = np.arange(len(s))
    ax.barh(y, s.shots, color=[cols[v] for v in s.split])
    for yi, r in zip(y, s.itertuples()):
        ax.text(r.shots + 120, yi, f"{r.shots:,} shots, {r.matches} m", va="center", fontsize=5.8)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(c, c) for c in s.competition_label], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 15500)
    ax.set_xlabel("Non-penalty shots", fontsize=7.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=cols[k], label=names[k]) for k in cols], fontsize=5.8, loc="lower right", frameon=False)
    save_fig(fig, "fig_data_overview.png")


def fig_shot_map():
    f = pd.read_parquet(PROC / "shots_features.parquet")
    d = f[f.split == "dev"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for ax, what in zip(axes, ["count", "rate"]):
        _half_pitch(ax, 70)
        if what == "count":
            hb = ax.hexbin(d.shot_x, d.shot_y, gridsize=(26, 26), extent=(70, 120, 0, 80), cmap="Blues", mincnt=1, bins="log")
            ax.set_title("Where development shots are taken (log count)", fontsize=8)
        else:
            hb = ax.hexbin(d.shot_x, d.shot_y, C=d.goal, reduce_C_function=np.mean, gridsize=(26, 26),
                           extent=(70, 120, 0, 80), cmap="OrRd", mincnt=15, vmin=0, vmax=0.5)
            ax.set_title("Goal rate by location (cells with 15+ shots)", fontsize=8)
        cb = fig.colorbar(hb, ax=ax, fraction=0.035, pad=0.02)
        cb.ax.tick_params(labelsize=6)
        ax.set_xlim(70, 121); ax.set_ylim(0, 80)
    save_fig(fig, "fig_shot_map.png")


def fig_feature_effects():
    f = pd.read_parquet(PROC / "shots_features.parquet")
    d = f[(f.split == "dev")].copy()
    d["angle_deg"] = np.degrees(d.angle)
    panels = [("distance", "Distance to goal centre", np.arange(0, 42, 3)),
              ("angle_deg", "Goal-mouth angle (degrees)", np.arange(0, 75, 5)),
              ("gk_dist_shooter", "Goalkeeper-shooter distance", np.arange(0, 40, 3)),
              ("gk_coverage", "Goalkeeper coverage", np.linspace(0, 1, 11)),
              ("lane_obstruction", "Lane obstruction (defenders)", np.linspace(0, 1, 11)),
              ("open_goal_fraction", "Open-goal fraction", np.linspace(0, 1, 11))]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
    for ax, (c, lab, edges) in zip(axes.ravel(), panels):
        x = d[c].clip(edges[0], edges[-1] - 1e-9)
        b = pd.cut(x, edges, include_lowest=True)
        g = d.groupby(b, observed=True).goal.agg(["mean", "size"])
        g = g[g["size"] >= 30]
        mids = np.array([iv.mid for iv in g.index])
        se = np.sqrt(g["mean"] * (1 - g["mean"]) / g["size"])
        ax.errorbar(mids, g["mean"], yerr=1.96 * se, fmt="o-", ms=3, lw=1, color="#C44E52", capsize=1.5)
        ax2 = ax.twinx()
        ax2.bar(mids, g["size"], width=(edges[1] - edges[0]) * 0.85, color="#cccccc", alpha=0.6, zorder=0)
        ax2.set_yticks([]); ax2.spines["right"].set_visible(False); ax2.spines["top"].set_visible(False)
        ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
        ax.set_xlabel(lab, fontsize=7.5)
        ax.set_ylabel("Goal rate", fontsize=7)
        ax.tick_params(labelsize=6.5)
    fig.suptitle("Observed goal rate by feature value, development shots (grey bars: number of shots)", fontsize=8)
    save_fig(fig, "fig_feature_effects.png")


def fig_geometry_concepts():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    S = (104.0, 30.0)
    for ax in axes:
        _half_pitch(ax, 80)
        ax.set_xlim(96, 121); ax.set_ylim(24, 50)
        ax.scatter(*S, marker="*", s=90, c="k", zorder=5)
    # (a) distance and angle
    ax = axes[0]
    ax.add_patch(Polygon([S, (120, 36), (120, 44)], fc="#FFD27F", ec="#E69F00", alpha=0.5))
    ax.plot([S[0], 120], [S[1], 40], "k--", lw=0.8)
    ax.text(111.5, 33.0, "d", fontsize=9, style="italic")
    ax.text(106.2, 32.6, r"$\theta$", fontsize=9)
    ax.set_title("(a) distance $d$ and angle $\\theta$", fontsize=8)
    # (b) blocked angle by a defender disc
    ax = axes[1]
    D, r = (112.0, 36.0), 0.5 * 2.2   # drawn larger than real for visibility
    ang = math.atan2(D[1] - S[1], D[0] - S[0]); dd = math.hypot(D[0] - S[0], D[1] - S[1]); dl = math.asin(r / dd)
    for a in (ang - dl, ang + dl):
        ax.plot([S[0], 120], [S[1], S[1] + (120 - S[0]) * math.tan(a)], color="#8C564B", lw=0.8)
    lo = math.atan2(36 - S[1], 120 - S[0]); hi = math.atan2(44 - S[1], 120 - S[0])
    ax.add_patch(Polygon([S, (120, 36), (120, 44)], fc="#FFD27F", ec="#E69F00", alpha=0.35))
    blo, bhi = max(lo, ang - dl), min(hi, ang + dl)
    if bhi > blo:
        y1 = S[1] + (120 - S[0]) * math.tan(blo); y2 = S[1] + (120 - S[0]) * math.tan(bhi)
        ax.add_patch(Polygon([S, (120, y1), (120, y2)], fc="#8C564B", alpha=0.35))
    ax.add_patch(Circle(D, r, fc="#8C564B", ec="k", lw=0.6))
    ax.set_title("(b) angle hidden by a defender", fontsize=8)
    ax.text(81, 47.5, "lane obstruction = brown share\nof the yellow goal-mouth angle", fontsize=6, va="top")
    # (c) goalkeeper position
    ax = axes[2]
    K = (118.0, 41.5)
    ax.plot([S[0], 120], [S[1], 40], "k--", lw=0.8)
    ax.add_patch(Circle(K, 1.0, fc="#C44E52", alpha=0.6, ec="k", lw=0.6))
    # perpendicular foot
    vx, vy = 120 - S[0], 40 - S[1]; t = ((K[0] - S[0]) * vx + (K[1] - S[1]) * vy) / (vx * vx + vy * vy)
    F = (S[0] + t * vx, S[1] + t * vy)
    ax.plot([K[0], F[0]], [K[1], F[1]], color="#C44E52", lw=1.2)
    ax.plot([K[0], 120], [K[1], K[1]], color="#4C72B0", lw=1.2)
    ax.plot([S[0], K[0]], [S[1], K[1]], color="#999", lw=0.8, ls=":")
    ax.text(81, 47.5, "red: offset from shot line\nblue: distance off goal line\ngrey: distance to shooter", fontsize=5.8, va="top")
    ax.set_title("(c) goalkeeper features", fontsize=8)
    save_fig(fig, "fig_geometry_concepts.png")


def fig_xg_examples():
    pred = pd.read_parquet(PROC / "test_predictions.parquet")
    feats = pd.read_parquet(PROC / "shots_features.parquet").set_index("event_id")
    raw = pd.read_parquet(PROC / "shots_raw.parquet").set_index("event_id")
    p = pred[(pred.split == "test")].copy()
    p = p[feats.loc[p.event_id, "shot_type"].values == "Open Play"]
    picks = []
    for target, goal in [(0.04, 0), (0.25, 1), (0.65, 1)]:
        c = p[(p.goal == goal)].assign(d=lambda t: (t.gb_D - target).abs()).sort_values("d")
        picks.append(c.iloc[0])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    for ax, r in zip(axes, picks):
        fr = feats.loc[r.event_id]
        ff = parse_ff(raw.loc[r.event_id, "ff"])
        x, y = fr.shot_x, fr.shot_y
        if ff is not None:
            gk = ff[(ff[:, 2] == 0) & (ff[:, 4] == 1)]
            if len(gk) and gk[0, 0] < 60:
                _, _, ff = mirror(0, 0, ff)
        _half_pitch(ax, 90)
        ax.add_patch(Polygon([[x, y], [120, 36], [120, 44]], fc="#FFD27F", ec="#E69F00", alpha=0.45))
        if ff is not None:
            for px, py, tm, _, kp in ff:
                if tm:
                    ax.scatter(px, py, c="#4C72B0", s=14, zorder=3)
                elif kp:
                    ax.scatter(px, py, c="#C44E52", marker="s", s=20, zorder=4)
                else:
                    ax.scatter(px, py, c="#8C564B", s=14, zorder=3)
        ax.scatter(x, y, marker="*", s=80, c="k", zorder=5)
        ax.set_xlim(90, 121); ax.set_ylim(18, 62)
        ax.set_title(f"{SHORT.get(r.competition_label, r.competition_label)}: {'goal' if r.goal else 'no goal'}\n"
                     f"our xG {r.gb_D:.2f} (basic only {r.gb_A:.2f}), StatsBomb {r.sb:.2f}", fontsize=7)
        ax.text(91, 19.5, f"dist {fr.distance:.1f}, open goal {fr.open_goal_fraction:.2f}\nlane obstr. {fr.lane_obstruction:.2f}, GK cov. {fr.gk_coverage:.2f}",
                fontsize=5.8, va="bottom")
    save_fig(fig, "fig_xg_examples.png")


def fig_roc_hist():
    from sklearn.metrics import roc_curve
    pred = pd.read_parquet(PROC / "test_predictions.parquet")
    d = pred[pred.split == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    for k, lab, c, ls in [("gb_D", "GB D (all features)", COLORS["gb"], "-"), ("gb_A", "GB A (basic)", COLORS["gb"], ":"),
                          ("lr_D", "LR D", COLORS["lr"], "-"), ("sb", "StatsBomb xG", COLORS["sb"], "--"),
                          ("lr_da", "distance + angle", COLORS["lr_da"], "-.")]:
        fpr, tpr, _ = roc_curve(d.goal, d[k])
        ax.plot(fpr, tpr, color=c, ls=ls, lw=1.1, label=f"{lab} (AUC {fast_auc(d.goal.values, d[k].values):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.6)
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("ROC, held-out men's tournaments", fontsize=8.5)
    ax.legend(fontsize=6, loc="lower right")
    ax = axes[1]
    bins = np.linspace(0, 1, 41)
    for g, c, lab in [(0, "#666666", f"no goal (n={int((d.goal == 0).sum()):,})"), (1, "#C44E52", f"goal (n={int(d.goal.sum())})")]:
        v = d.loc[d.goal == g, "gb_D"]
        ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=1.3, color=c, label=lab)
    ax.set(xlabel="Predicted xG (GB D)", ylabel="% of shots in group")
    ax.set_title("xG for goals and non-goals", fontsize=8.5)
    ax.legend(fontsize=6.5)
    save_fig(fig, "fig_roc_hist.png")


def stage_figures():
    fig_pipeline()
    fig_data_overview()
    fig_shot_map()
    fig_feature_effects()
    fig_geometry_concepts()
    fig_xg_examples()
    fig_roc_hist()
    fig_geometry()
    if (RESULTS / "latency.csv").exists():
        fig_latency()
    fig_ablation()
    fig_differences()
    fig_ff_gain_by_set()
    fig_logo()
    fig_reliability()
    fig_total_xg()


# =============================================================================
STAGES = ["extract", "features", "train", "evaluate", "latency", "figures"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all"] + STAGES)
    ap.add_argument("--quick", action="store_true", help="tiny run (12 matches per split) to test the code")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for d in (RAW, PROC, RESULTS, MODELS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    for stage in (STAGES if args.stage == "all" else [args.stage]):
        log.info("=== %s ===", stage)
        if stage == "extract":
            stage_extract(args.quick)
        else:
            globals()[f"stage_{stage}"]()


if __name__ == "__main__":
    main()
