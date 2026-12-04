#!/usr/bin/env python3
"""Rank the small games in one snapshot that are most likely to reach
100,000 total visits in the 30 days after the snapshot.

The program reads a snapshot (one JSON object with a "games" list) from
/input/<id>.in, or from argv[1] when two arguments are given, and writes
{"ranked": [...]} to /output/<id>.out (or argv[2]). Only games under
25,000 visits are eligible, and at most ten ids are returned.

How it picks: for every game it builds 28 numeric features describing
its level, its recent growth, how spiky its history is, whether it just
launched, and how the whole platform is drifting that week. Three
different forecasts are then made from those features -- a logistic
model for the chance of breaking out, a ridge model for the future
visit total, and a decayed geometric projection of the recent level --
and the games are ordered by the average of their ranks across the
three forecasts. On a week where the platform is sinking and no game
looks strong, it answers with an empty list. The length of the list is
chosen to maximise the expected score under the logistic model's own
probabilities, so quiet weeks get short lists and hot weeks long ones.

Only the standard library is used and the run is deterministic.
"""

import json
import math
import os
import sys

# Feature names, in the order the fitted numbers below are stored.
FEATURES = [
    "log_visits", "fav", "sess", "age", "log_last", "log_m7", "log_m3",
    "s7r", "s14", "halfr", "r2", "spike", "last_over_m7", "npos", "new",
    "launch", "wd", "proj_log", "need_log", "fav_x_sess",
    "launch_fav", "launch_sess", "launch_loglast", "spike_s7r", "s7r_x_r2",
    "launch_level", "need_rate", "pos_frac",
]

# Logistic model: one weight per feature, plus a bias. A feature is
# centred and scaled before it is multiplied by its weight.
LOG_W = [
    0.1528924241, 0.4387057289, 0.2369191428, -0.3337182549,
    0.4800192405, 0.160298878, 0.2598151309, -0.1277980776,
    0.5643463974, -0.1617723412, 0.3253539863, -0.4778243903,
    0.3580108007, -0.008640149753, 0.1090988565, 0.1090988565,
    0.678842396, 0.02725159691, 0.1237999436, -0.02035579115,
    0.01601099561, 0.2043397827, 0.09954047773, -0.3622692314,
    0.598767868, 0.2942983285, -0.2827363063, -0.008640149753,
]
LOG_B = -5.618797619

# Centring and scaling shared by the logistic and the ridge model.
CENTER = [
    3.500166682, 0.05246721001, 13.89870968, 97.71956989,
    2.03974701, 1.994842056, 2.033267674, 0.01042995899,
    0.01410180956, 0.01600591553, 0.3657259908, 4.831518577,
    1.369390731, 11.9316129, 0.127311828, 0.127311828,
    -0.001075793937, 4.027938861, 4.971361185, 0.8678214958,
    0.006615150381, 1.700387097, 0.3208618853, 0.1250112011,
    0.008792394012, 2.039916216, 1.454323714, 0.8522580645,
]
SCALE = [
    0.5716711241, 0.02984697493, 7.748135707, 130.0556922,
    0.7012954138, 0.6715184695, 0.6901646744, 0.1068829295,
    0.07159578832, 0.07279666196, 0.335658101, 7.23618325,
    1.192285218, 4.027759934, 0.3333219561, 0.3333219561,
    0.01874963194, 0.71594128, 0.03104195761, 0.8428996266,
    0.02059840072, 5.22828246, 0.8552677291, 0.8437670133,
    0.05892544911, 0.6760351124, 0.690088279, 0.2876971381,
]

# Ridge model: one weight per feature, plus an intercept kept apart.
RIDGE_W = [
    0.09098095766, 0.04645292497, 0.03579368297, -0.012761265,
    0.8575311013, -1.179374236, 0.4689958089, -0.1282457477,
    0.287149396, -0.1026648917, 0.01867512282, -0.1636917706,
    -0.1676339949, -0.03684353957, 0.02711550229, 0.02711550229,
    0.06416563131, -0.2008857484, 0.02714296157, -0.03347312521,
    0.02539056224, 0.04809143569, -0.1558294402, -0.1020218654,
    0.2374675028, 0.3279618176, -0.3200621431, -0.03684353955,
]
RIDGE_B = 3.477918494

# Ensemble: how much each forecast's ranking counts (all equal here).
ENS_W = (1.0, 1.0, 1.0)
# Quiet-week gate: platform drift at or below this, with no strong
# candidate, means the answer is an empty list.
DRIFT_CUT = -0.018
STRONG_MIN = 0.35


def ols_slope(xs, ys):
    """Slope of the ordinary least-squares line through (x, y) pairs."""
    n = len(xs)
    if n < 3:
        return 0.0
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    spread = sum((x - mean_x) ** 2 for x in xs)
    if spread == 0:
        return 0.0
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / spread


def median_of(values):
    """Plain median; an even count averages the two middle values."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def full_log_slope(daily):
    """Log-slope of a whole daily series, over its positive days only.

    Returns 0 when fewer than four days have visits.
    """
    days = [i for i, v in enumerate(daily) if v > 0]
    if len(days) < 4:
        return 0.0
    logs = [math.log(daily[i]) for i in days]
    return ols_slope(days, logs)


def platform_drift(games):
    """Median log-slope of the established games (>= 25000 visits)."""
    slopes = [full_log_slope(g["daily_visits"]) for g in games
              if g["visits"] >= 25000]
    return median_of(slopes) if slopes else 0.0


def build_features(game, drift):
    """Compute the 28 features for one game, in FEATURES order.

    Returns a dict keyed by feature name, plus the game's visits.
    """
    daily = [float(v) for v in game["daily_visits"]]
    n = len(daily)
    total = game["visits"]
    fav = game["favorites"] / max(total, 1)
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    npos = sum(1 for x in daily if x > 0)
    last = daily[-1]
    if n >= 7:
        mean7 = sum(daily[-7:]) / 7.0
    else:
        mean7 = sum(daily) / max(n, 1)
    mean3 = sum(daily[-3:]) / 3.0
    med_prev = median_of(daily[:-1]) if n > 1 else 0.0
    positive = [x for x in daily if x > 0]
    mean_pos = sum(positive) / len(positive) if positive else 0.0

    # Robust seven-day slope: drop the spike day (the tail's maximum)
    # and fit the log of the remaining positive days.
    tail = daily[-7:]
    peak = max(tail)
    xs7, ys7 = [], []
    for k in range(len(tail)):
        if tail[k] > 0 and tail[k] < peak:
            xs7.append(k)
            ys7.append(math.log(tail[k]))
    slope7 = ols_slope(xs7, ys7)

    # Whole-series log slope and its R-squared.
    days = [i for i, x in enumerate(daily) if x > 0]
    if len(days) >= 4:
        logs = [math.log(daily[i]) for i in days]
        slope14 = ols_slope(days, logs)
        avg_x = sum(days) / len(days)
        avg_y = sum(logs) / len(logs)
        resid = sum((y - (avg_y + slope14 * (i - avg_x))) ** 2
                    for i, y in zip(days, logs))
        total_var = sum((y - avg_y) ** 2 for y in logs)
        r2 = 1.0 - resid / total_var if total_var > 0 else 0.0
    else:
        slope14, r2 = 0.0, 0.0

    # Half ratio: how the last three positive days compare with the
    # first three, spread over the positive days in between.
    if len(positive) >= 6:
        first3 = sum(positive[:3]) / 3.0
        last3 = sum(positive[-3:]) / 3.0
        halfr = math.log(max(last3, 1.0) / max(first3, 1.0)) / max(len(positive) - 3, 1)
    else:
        halfr = 0.0

    # Shrink the three noisy slopes towards zero when a game has few
    # positive days; everything downstream uses the shrunk values.
    shrink = npos / (npos + 1.5) if npos > 0 else 0.0
    slope7 *= shrink
    slope14 *= shrink
    halfr *= shrink

    spike = min(last / max(med_prev, 1.0), 20.0)
    launch = 1.0 if npos <= 4 else 0.0
    log_last = math.log10(max(last, 1.0))

    # Thirty-day projection: grow the recent level at the robust rate,
    # with the growth itself decaying a little each day.
    growth = max(min(slope7 + drift * 0.5, 0.30), -0.05)
    level = max(mean3, 1.0)
    projected = 0.0
    for t in range(30):
        level *= math.exp(growth * (0.96 ** t))
        projected += level

    feats = {
        "log_visits": math.log10(max(total, 1)),
        "fav": fav,
        "sess": sess,
        "age": age,
        "log_last": log_last,
        "log_m7": math.log10(max(mean7, 1.0)),
        "log_m3": math.log10(max(mean3, 1.0)),
        "s7r": slope7,
        "s14": slope14,
        "halfr": halfr,
        "r2": r2,
        "spike": spike,
        "last_over_m7": last / max(mean7, 1.0),
        "npos": npos,
        "new": 1.0 if age <= 4 else 0.0,
        "launch": launch,
        "wd": drift,
        "proj_log": math.log10(max(total + projected, 1.0)),
        "need_log": math.log10(max(100000 - total, 1)),
        "fav_x_sess": fav * sess,
        "launch_fav": launch * fav,
        "launch_sess": launch * sess,
        "launch_loglast": launch * log_last,
        "spike_s7r": spike * slope7,
        "s7r_x_r2": slope7 * r2,
        "launch_level": math.log10(max(mean_pos, 1.0)),
        "need_rate": math.log10(max((100000.0 - total) / 30.0, 1.0) / max(mean_pos, 1.0)),
        "pos_frac": npos / max(n, 1),
        "visits": total,
    }
    return feats


def linear_score(weights, feats):
    """Centred, scaled dot product of one weight list with the features."""
    total = 0.0
    for w, name in zip(weights, FEATURES):
        total += w * (feats[name] - CENTER[FEATURES.index(name)]) / SCALE[FEATURES.index(name)]
    return total


def rank_entry(games):
    """Score every eligible game and return the chosen id list."""
    drift = platform_drift(games)
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    feat_list = [build_features(g, drift) for g in eligible]

    chance = []
    totals = []
    projected = []
    for feats in feat_list:
        z = linear_score(LOG_W, feats) + LOG_B
        z = max(min(z, 30.0), -30.0)
        chance.append(1.0 / (1.0 + math.exp(-z)))
        log_future = linear_score(RIDGE_W, feats) + RIDGE_B
        totals.append(feats["visits"] + 10.0 ** log_future)
        projected.append(feats["proj_log"])

    # Rank-average ensemble: a game's total is the sum of its ranks
    # (best = 0) across the three forecasts, each weighted equally.
    count = len(eligible)
    rank_sum = [0.0] * count
    for scores, weight in ((chance, ENS_W[0]), (totals, ENS_W[1]),
                           (projected, ENS_W[2])):
        order = sorted(range(count), key=lambda j: -scores[j])
        for place, j in enumerate(order):
            rank_sum[j] += weight * place
    order = sorted(range(count), key=lambda j: rank_sum[j])

    # Quiet week: sinking platform and no strong candidate -> no picks.
    if drift <= DRIFT_CUT and max(chance) < STRONG_MIN:
        return []

    # How many picks: maximise the expected score under the logistic
    # model's own probabilities, with position weights 1/log2(i+1).
    pos_w = [1.0 / math.log2(i + 1) for i in range(1, 11)]
    top_chance = [chance[j] for j in order[:10]]
    expected_breakouts = int(round(sum(chance)))
    best_len, best_val = 1, 0.0
    for length in range(1, min(10, len(top_chance)) + 1):
        num = sum(top_chance[i] * pos_w[i] for i in range(length))
        denom_at = max(length, min(expected_breakouts, 10))
        val = num / sum(pos_w[:denom_at])
        if val > best_val:
            best_val, best_len = val, length
    return [eligible[j]["id"] for j in order[:best_len]]


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        in_path = os.path.join(in_dir, names[0])
        out_dir = "/output"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_entry(snapshot["games"])
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
