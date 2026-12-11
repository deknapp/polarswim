"""Infer stroke per length, without labels.

Polar reports `OTHER` for every length on an arm-worn sensor, so there is no
ground truth to train against and no vendor label to fall back on. What we do have
is 7,000+ lengths of timing plus a 1 Hz heart-rate stream, and enough structure to
work with:

  1. Reps and sets.  A gap over `REST_GAP_S` is a rest; below it the swimmer never
     stopped, so those lengths are one continuous **rep** — four unbroken lengths of
     a 25 yd pool is a 100, not four 25s, and reporting it as four 25s misdescribes
     the practice. Consecutive reps of equal distance form a **set** (4x100). The
     rep is the unit a swimmer thinks in; the set is the unit with enough lengths
     to estimate from, so statistics are computed over the set.

  2. Turn-detection defects.  Polar's turn detection misses walls, fusing two
     lengths into one record. A slow length is ambiguous on its own — it could be a
     merged pair or a genuinely slow drill — but not in context: a merge is an
     ISOLATED near-integer multiple of its set's median, while a drill set is
     uniformly slow. Repairing this first matters, because an unrepaired 2x length
     would otherwise be classified as a stroke.

  3. Pace and cost.  Per length we derive normalized pace (seconds per 25 yd, so
     pools are comparable) and heart-rate cost above that workout's own baseline.
     These two axes separate strokes that a single axis cannot: breaststroke is
     slow AND cheap (long glide), while a weak backstroke is slow AND expensive.
     That matters because per-swimmer speed ORDER is not universal — plenty of
     swimmers are slower at backstroke than breaststroke — so nothing here assumes
     a ranking. Clusters are found in the data and identified by their signature.

Identification anchors, in descending confidence:
    freestyle   the dominant fast cluster (the most-swum stroke for most swimmers)
    other       slow, uniform sets with low cost — drill and kick
    butterfly   the highest cost per unit pace, whatever its speed
    breast/back split on cost rather than speed; `undetermined` when they overlap

Everything the model learns is written to `model_params` and reused, so estimates
tighten as more workouts are synced. If ground-truth labels are ever supplied, the
same table is where they would pin the clusters.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Engine

from .models import hr_samples, lengths, workouts

REFERENCE_LENGTH_M = 22.86          # 25 yards; the unit all pace is normalized to
# A gap longer than this is a rest; at or below it the swim is continuous. The
# observed distribution is sharply bimodal — 64.6% of gaps are exactly zero and
# only 0.5% fall between zero and two seconds — so anything from 0.5 s to 5 s
# gives the same answer. Two seconds sits comfortably in that dead zone.
REST_GAP_S = 2.0
HR_LAG_S = 15                       # cardiac response lag when attributing HR
CLASSES = ("freestyle", "backstroke", "breaststroke", "butterfly",
           "kick", "drill", "other", "undetermined")

# Kick and drill are both "slow on purpose", and they are not the same thing —
# one trains the legs and the other trains the catch — so reporting 500 yards of
# `other` answers neither "how much did I kick" nor "how much technique work did
# I do". What separates them is HOW slow, and the separation is physiological
# rather than arbitrary: take the arms away and a swimmer holds roughly 55-70% of
# their swimming speed, so a kick set lands around 1.4-1.8 times their swimming
# pace. A drill keeps the arms, loses only the efficiency, and lands nearer
# 1.15-1.35.
#
# Expressed as a ratio to the swimmer's OWN freestyle pace on the day, which is
# the only form that transfers: this swimmer's free pace runs from 17 to 25 s per
# 25 yd across the history, so no absolute threshold could hold.
#
# The boundary at 1.45 is the one genuinely arbitrary number here, sitting in the
# gap between the two ranges. It is applied only WITHIN work already identified
# as not-a-stroke, so it renames rather than reclassifies, and a wrong call costs
# a label rather than a stroke. Below 1.18 the set is barely slow at all and gets
# no name: a drill and an easy freestyle length are indistinguishable there, and
# 266 lengths of this history sit in that band — 157 of them currently read as
# freestyle, which is what the swimmer's own corrections are for.
KICK_PACE_RATIO = 1.45
# Backstroke vs breaststroke needs this many annotated lengths of each before
# their pace split is learned (see `learn_back_breast`).
BACK_BREAST_MIN_LABELS = 8
DRILL_PACE_RATIO = 1.18

# Four of those eight are not strokes. `kick` and `drill` are lengths swum on
# purpose but not swum as a stroke, `other` is the same thing where the two
# cannot be told apart, and `undetermined` is the classifier saying it could not
# tell at all. None belongs in a number that answers "how well did I swim", and
# none can be ranked for speed: a single-arm drill is slow because it is a drill,
# so putting it on the same pace scale as a freestyle 50 makes the drill look
# terrible and the ranking meaningless.
#
# So the two lists are named once, here, and every summary that means "the
# swimming" filters on NAMED_STROKES rather than re-deciding what counts.
NAMED_STROKES = ("freestyle", "backstroke", "breaststroke", "butterfly")
UNNAMED_STROKES = ("kick", "drill", "other", "undetermined")


@dataclass
class Repair:
    """One turn-detection defect we corrected.

    Both defects are expressed the same way, as how many real pool lengths one
    record covers. A missed wall fuses two lengths into one record (factor 2); a
    spurious wall splits one length across two records (factor 0.5 each). Dividing
    the record's time by its factor recovers the per-length pace in both cases,
    which is why one field describes both defects.
    """
    workout_id: int
    idx: int
    observed_s: float
    set_median_s: float
    factor: float                   # real lengths this record covers: 2, 3, 4, or 0.5
    kind: str                       # 'merged' | 'split'


@dataclass
class AnalysisResult:
    predictions: list[dict] = field(default_factory=list)
    params: dict[str, dict[str, float]] = field(default_factory=dict)
    repairs: list[Repair] = field(default_factory=list)
    im_rounds: list["IMRound"] = field(default_factory=list)
    stroke_patterns: list = field(default_factory=list)
    n_lengths: int = 0
    # Held-out accuracy of the label-trained model against the rules, and
    # whether it was used (see `learn.beats_rules`).
    model_gate: dict = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        out = {c: 0 for c in CLASSES}
        for p in self.predictions:
            out[p["predicted"]] = out.get(p["predicted"], 0) + 1
        return {k: v for k, v in out.items() if v}


# --- loading ---------------------------------------------------------------
def load_lengths(engine: Engine, workout_id: int | None = None,
                 keep_excluded: bool = False) -> pd.DataFrame:
    """Lengths joined to their workout, with pool length resolved.

    Polar sometimes omits `poolInfo` entirely. When it does, the pool length is
    still recoverable as distance / length-count, so those workouts stay usable
    instead of being dropped.

    Lengths that were not swimming (see `detect_junk` and `polarswim exclude`)
    are left out, so no view counts, averages or classifies them. Only the
    analysis that decides which they are asks for them back.
    """
    stmt = (sa.select(
                lengths.c.workout_id, lengths.c.idx, lengths.c.start_offset_s,
                lengths.c.duration_s, lengths.c.polar_style,
                workouts.c.start_time, workouts.c.pool_length_m,
                workouts.c.distance_m, workouts.c.n_lengths)
            .select_from(lengths.join(workouts, lengths.c.workout_id == workouts.c.id)))
    if workout_id is not None:
        stmt = stmt.where(lengths.c.workout_id == workout_id)

    with engine.connect() as c:
        df = pd.DataFrame(c.execute(stmt.order_by(
            lengths.c.workout_id, lengths.c.idx)).mappings().all())
    if df.empty:
        return df

    derived = df["distance_m"] / df["n_lengths"].replace(0, np.nan)
    # Both cast to float first: where every pool_length_m is NULL the column
    # arrives as object dtype, and filling it then silently downcasts — which
    # pandas deprecates and will stop doing.
    df["pool_m"] = (df["pool_length_m"].astype(float)
                    .fillna(derived.astype(float)))
    df = df[df["pool_m"].notna() & (df["pool_m"] > 0)].copy()
    df["pace_s"] = df["duration_s"] * (REFERENCE_LENGTH_M / df["pool_m"])
    if not keep_excluded:
        from . import db
        gone = db.load_excluded(engine, None if workout_id is None else [workout_id])
        if gone:
            keep = [(w, i) not in gone for w, i in zip(df["workout_id"], df["idx"])]
            df = df[keep].copy()
    return df


# --- lengths that were not swimming ------------------------------------------
# Polar starts counting when the watch starts, and a swimmer does not start
# swimming then: they stand at the wall, fiddle with the strap, push off and stop.
# Those come out as "lengths", and a quarter of this history opens with some. On
# 2026-09-28 the first five went 20, 16, 30, 16 and 15 s, at 82-99 bpm, against a
# working heart rate of 116+ once the swim began.
#
# Two things have to agree, because either alone describes ordinary swimming:
#   * heart rate. Every rep still sits well below the day's working level. Not
#     enough on its own: the first length of ANY swim is low (median 18 bpm under
#     the day's 10th percentile here), because the heart has not caught up yet.
#   * pace. Somewhere in that low-HR run is a "length" faster than this swimmer
#     can go: under three-quarters of the day's own fast pace, 16 s where the
#     fastest real 25 of the day is 21.6 s.
# The junk is everything up to the last rep that has both, so a normal-looking
# 30 s record in the middle of the fiddling goes with it, and the first rep that
# raises the heart rate ends the search.
#
# Only the START is searched. Mid-workout, an impossible record between rests is
# far more often a real length whose wall time Polar put in the wrong place, and
# deleting it would lose yards that were swum; those are the repair step's job.
JUNK_FAST_RATIO = 0.75
JUNK_HR_BELOW_P10 = 10.0            # bpm under the day's 10th-percentile length HR


def length_hr(g: pd.DataFrame, series: np.ndarray | None) -> np.ndarray:
    """Mean heart rate over each length, shifted by the cardiac lag."""
    out = np.full(len(g), np.nan)
    if series is None or not len(series):
        return out
    for k, (a, d) in enumerate(zip(g["start_offset_s"], g["duration_s"])):
        lo = int(a) + HR_LAG_S
        hi = min(int(a + d) + HR_LAG_S, len(series))
        if lo < hi:
            out[k] = float(np.mean(series[lo:hi]))
    return out


def detect_junk(df: pd.DataFrame, hr: dict[int, np.ndarray]) -> list[tuple[int, int]]:
    """Lengths at the start of a workout that were not swimming.

    `df` must carry `rep_id` (see `assign_sets`). A workout with no heart rate is
    left alone: pace alone cannot tell the fiddling from a false turn.
    """
    out: list[tuple[int, int]] = []
    for wid, g in df.groupby("workout_id", sort=True):
        g = g.sort_values("idx")
        h = length_hr(g, hr.get(int(wid)))
        if np.isfinite(h).sum() < 10:
            continue
        floor = float(np.nanpercentile(h, 10)) - JUNK_HR_BELOW_P10
        fast = float(np.nanpercentile(g["pace_s"], 15)) * JUNK_FAST_RATIO
        g = g.assign(_hr=h)
        last = None
        for rid, r in g.groupby("rep_id", sort=True):
            mean_hr = r["_hr"].mean()
            if not np.isfinite(mean_hr) or mean_hr >= floor:
                break                       # the swimmer is working: the swim has begun
            if (r["pace_s"] < fast).any():
                last = rid
        if last is not None:
            out += [(int(wid), int(i)) for i in g.loc[g["rep_id"] <= last, "idx"]]
    return out


# Mid-workout, a "length" far faster than this swimmer swims a 25 is not a 25 of
# any stroke: 2026-12-06 after the main set, he did flip-turn practice and Polar
# logged 15.2-18.4 s lengths against a day's free of 23.2 s. He said: count the
# distance, but anything absurdly fast is drill by default. "Absurd" is under 80%
# of the day's free: faster than his confirmed sprint finish (17.6 s on a 23.2 s
# day, 10/6), which a plan names free and so keeps. Repaired records are left to
# the repair (their factor already says what Polar got wrong), and a plan or a
# correction outranks this, because both are applied after it.
#
# Slower than that, a fast length is still drill when the heart says nobody was
# racing: under 90% of the day's free at a heart rate below the day's 10th-
# percentile length (12/6: 19.2-20.8 s turns at 99-105 bpm on a day that worked
# at 150+). A real sprint 25 is never swum at resting heart rate.
#
# The other way round, a rep that is absurdly fast AND drives the heart into the
# day's top tenth is a sprint, not a drill: 12/7 his sprint 50s logged 20.0/20.8
# and 22.4/19.2 s on a 26 s day at 153-157 bpm, the day's peak, and this rule had
# called the first one drill. Across the history the rule's other catches sit
# low in their day's heart rate (all but 7 under the 75th percentile).
TOO_FAST_RATIO = 0.80
FAST_AT_REST_RATIO = 0.90
SPRINT_HR_RANK = 0.90


# Kick or drill, once a rep is known to be one of them: pace cannot say which
# for this swimmer (12/7: planned kick 29-44 s, drill 27-41 s a length), but the
# heart can. Kick runs cheaper. On every plan day holding both, kick's median HR
# cost sat below drill's, and against the day's median cost the planned kick
# reps ran 0.41-0.66 and drill 0.50-1.10. Rep mean under KICK_HR_REL is kick
# (0.85 was the best cut on the labelled lengths, 52/60).
# On the 60 planned kick/drill lengths the detector already called support,
# pace alone got 39 right, this 51 (any cut from 0.6 to 0.9 gives 50-52).
KICK_HR_REL = 0.85


def split_support_by_hr(df: pd.DataFrame) -> pd.DataFrame:
    """Re-name every kick/drill rep by its heart-rate cost against the day's."""
    if df.empty or "hr_cost" not in df.columns or "rep_id" not in df.columns:
        return df
    support = df["predicted"].isin(["kick", "drill"])
    if not support.any():
        return df
    keys = [df["workout_id"], df["rep_id"]]
    rep_cost = df["hr_cost"].groupby(keys).transform("mean")
    day = df.groupby("workout_id")["hr_cost"].transform("median")
    rel = rep_cost / day.where(day > 0)
    ok = support & rel.notna()
    if not ok.any():
        return df
    df = df.copy()
    df.loc[ok, "predicted"] = np.where(rel[ok] < KICK_HR_REL, "kick", "drill")
    return df


def label_too_fast(df: pd.DataFrame) -> pd.DataFrame:
    """Call drill every length absurdly fast for the day."""
    if df.empty or "free_ref_s" not in df.columns:
        return df
    pace = df["pace_s"]                 # per real length, after any repair
    factor = (df["length_factor"] if "length_factor" in df.columns
              else pd.Series(1.0, index=df.index))
    # Merges are kept: a "75" of 19.2 s lengths is the merge repair being fooled
    # by its fast neighbours. Split records (factor under 1) are the repair's.
    # Judged per REP: one fast record inside a continuous swim is Polar putting
    # a wall in the wrong place (10/30's planned free 200s), not a drill.
    whole = factor >= 1.0 - 1e-9
    keys = [df["workout_id"], df["rep_id"]] if "rep_id" in df.columns else [df.index]
    ratio = (pace / df["free_ref_s"]).groupby(keys).transform("mean")
    hit = whole & (ratio < TOO_FAST_RATIO)
    if "hr_abs" in df.columns and "workout_id" in df.columns:
        rep_peak = df["hr_abs"].groupby(keys).transform("max")
        rank = pd.Series(np.nan, index=df.index)
        for _, day in df.groupby("workout_id"):
            hr = day["hr_abs"].dropna().to_numpy()
            if hr.size:
                rank.loc[day.index] = [(hr < v).mean() if v == v else np.nan
                                       for v in rep_peak.loc[day.index]]
        hit &= ~(rank >= SPRINT_HR_RANK)
        p10 = df.groupby("workout_id")["hr_abs"].transform(
            lambda h: np.nanpercentile(h, 10) if h.notna().any() else np.nan)
        rep_hr = df["hr_abs"].groupby(keys).transform("mean")
        hit |= whole & (ratio < FAST_AT_REST_RATIO) & (rep_hr < p10)
    if not hit.any():
        return df
    df = df.copy()
    df.loc[hit, "predicted"] = "drill"
    if "pattern" in df.columns:
        df.loc[hit, "pattern"] = None
    return df


def load_hr(engine: Engine, workout_ids: list[int]) -> dict[int, np.ndarray]:
    """HR series per workout, indexed by whole seconds from start."""
    if not workout_ids:
        return {}
    stmt = (sa.select(hr_samples.c.workout_id, hr_samples.c.t_s, hr_samples.c.hr)
            .where(hr_samples.c.workout_id.in_(workout_ids))
            .order_by(hr_samples.c.workout_id, hr_samples.c.t_s))
    with engine.connect() as c:
        df = pd.DataFrame(c.execute(stmt).mappings().all())
    return {} if df.empty else {
        wid: g.sort_values("t_s")["hr"].to_numpy(dtype=float)
        for wid, g in df.groupby("workout_id")
    }


# --- structure -------------------------------------------------------------
def assign_sets(df: pd.DataFrame) -> pd.DataFrame:
    """Group lengths into reps, then reps into sets.

    A rep is an unbroken swim — consecutive lengths with no rest between them. A
    set is a run of consecutive reps covering the same distance, which is how a
    practice is actually written down (4x100, not 16x25).
    """
    df = df.sort_values(["workout_id", "idx"]).copy()
    end = df["start_offset_s"] + df["duration_s"]
    prev_end = end.groupby(df["workout_id"]).shift(1)
    gap = df["start_offset_s"] - prev_end
    df["rest_before_s"] = gap.fillna(0.0).clip(lower=0.0)

    new_rep = (gap > REST_GAP_S) | gap.isna()
    df["rep_id"] = new_rep.groupby(df["workout_id"]).cumsum().astype(int)
    df["rep_lengths"] = df.groupby(["workout_id", "rep_id"])["idx"].transform("size")

    # A set is a run of consecutive reps of equal length. Detect the run breaks on
    # one row per rep, then broadcast the set number back to every length.
    reps = (df.drop_duplicates(["workout_id", "rep_id"])
              .loc[:, ["workout_id", "rep_id", "rep_lengths"]].copy())
    changed = (reps["rep_lengths"] != reps.groupby("workout_id")["rep_lengths"].shift(1))
    reps["set_id"] = changed.groupby(reps["workout_id"]).cumsum().astype(int)
    df = df.merge(reps[["workout_id", "rep_id", "set_id"]],
                  on=["workout_id", "rep_id"], how="left")
    return df.sort_values(["workout_id", "idx"]).reset_index(drop=True)


def detect_merges(df: pd.DataFrame, max_factor: int = 4,
                  tolerance: float = 0.28) -> list[Repair]:
    """Find lengths that are really N lengths fused by a missed wall turn.

    A merged record sits at a near-integer multiple of its set's median AND is an
    outlier within that set. A uniformly slow set is a drill, not a defect — so
    the set's own median, not a global threshold, is the reference. Sets too short
    to have a trustworthy median are left alone.
    """
    repairs: list[Repair] = []
    day_med = df.groupby("workout_id")["pace_s"].median()
    for (wid, sid), g in df.groupby(["workout_id", "set_id"]):
        if len(g) < 4:
            repairs.extend(_short_set_merges(g, float(day_med[wid]), max_factor, tolerance))
            continue
        med = float(g["pace_s"].median())
        if med <= 0:
            continue
        for row in g.itertuples():
            ratio = row.pace_s / med
            if ratio < 1.6:
                continue                       # not long enough to be two lengths
            factor = int(round(ratio))
            if factor < 2 or factor > max_factor:
                continue
            if abs(ratio - factor) > tolerance:
                continue                       # not near-integer: a slow length
            repairs.append(Repair(wid, row.idx, row.pace_s, med,
                                  float(factor), "merged"))
    return repairs


def _short_set_merges(g: pd.DataFrame, day_med: float, max_factor: int,
                      tolerance: float) -> list[Repair]:
    """Merges in a set too short for its own median, read against the day's.

    Only a record INSIDE an unbroken swim, with a neighbour at ordinary pace on
    each side it has one: no stroke this swimmer swims runs at twice the day's
    median, so a 52 s record between a 26.4 and a 21.6 in one continuous swim is
    a missed wall (2026-09-30, lengths 1-3, a set of three the rule skipped).
    """
    out: list[Repair] = []
    if day_med <= 0 or "rep_id" not in g.columns:
        return out
    g = g.sort_values("idx")
    pace, reps = g["pace_s"].to_numpy(dtype=float), g["rep_id"].to_numpy()
    for k, row in enumerate(g.itertuples()):
        ratio = pace[k] / day_med
        factor = int(round(ratio))
        if ratio < 1.6 or not 2 <= factor <= max_factor or abs(ratio - factor) > tolerance:
            continue
        nbrs = [j for j in (k - 1, k + 1) if 0 <= j < len(g) and reps[j] == reps[k]]
        if nbrs and all(pace[j] / day_med <= 1.3 for j in nbrs):
            out.append(Repair(int(row.workout_id), int(row.idx), float(pace[k]),
                              day_med, float(factor), "merged"))
    return out


def detect_splits(df: pd.DataFrame, fast_ratio: float = 0.72,
                  pair_tolerance: float = 0.30) -> list[Repair]:
    """Find pairs of records that are really one length cut in two.

    The mirror image of a merge: instead of missing a wall, the sensor invents
    one, and a single length arrives as two impossibly fast records. One fast
    record on its own is just a fast length, so the evidence required is a PAIR —
    adjacent, with no rest between them (a swimmer cannot rest mid-length), each
    implausibly fast against the set's median, and together summing back to about
    one normal length. That conjunction is what a real sprint does not produce.
    """
    repairs: list[Repair] = []
    for (wid, sid), g in df.groupby(["workout_id", "set_id"]):
        if len(g) < 4:
            continue
        med = float(g["pace_s"].median())
        if med <= 0:
            continue
        rows = list(g.sort_values("idx").itertuples())
        i = 0
        while i < len(rows) - 1:
            a, b = rows[i], rows[i + 1]
            pair_ok = (
                b.idx == a.idx + 1                      # adjacent records
                and a.rep_id == b.rep_id                # no rest between them
                and a.pace_s / med < fast_ratio
                and b.pace_s / med < fast_ratio
                and abs((a.pace_s + b.pace_s) / med - 1.0) <= pair_tolerance
            )
            if pair_ok:
                for row in (a, b):
                    repairs.append(Repair(wid, row.idx, row.pace_s, med, 0.5, "split"))
                i += 2                                  # don't reuse b in a new pair
            else:
                i += 1
    return repairs


def detect_repairs(df: pd.DataFrame) -> list[Repair]:
    """Every turn-detection defect we can identify, of either kind."""
    return detect_merges(df) + detect_splits(df)


def apply_repairs(df: pd.DataFrame, repairs: list[Repair]) -> pd.DataFrame:
    """Correct the pace of repaired records, then restate the set statistics.

    Detecting a defect is only half the job: until the correction is applied, a
    merged record still carries a doubled time, still falls past the slow end of
    the distribution, and is still classified on a pace no swimmer swam. So the
    record's pace is divided by the number of lengths it covers, and every
    set-level statistic derived from pace is recomputed from the corrected values.

    `pace_s` afterwards always means "seconds per real pool length". The observed
    figure is preserved as `pace_observed_s` — Polar's record is data, and the
    correction is inference, so the two are never conflated.
    """
    df = df.copy()
    df["pace_observed_s"] = df["pace_s"]
    df["length_factor"] = 1.0
    if repairs:
        factors = {(r.workout_id, r.idx): r.factor for r in repairs}
        key = list(zip(df["workout_id"], df["idx"]))
        df["length_factor"] = [factors.get(k, 1.0) for k in key]
        df["pace_s"] = df["pace_observed_s"] / df["length_factor"]
    return _set_stats(df)


# --- features --------------------------------------------------------------
def add_features(df: pd.DataFrame, hr: dict[int, np.ndarray]) -> pd.DataFrame:
    """Attach heart-rate cost and set-relative pace to each length.

    HR is expressed above each workout's own 10th percentile so that fitness,
    day-to-day variation, and warm-up drift cancel out. The read window is shifted
    by the cardiac lag, otherwise a length's HR reflects the previous one.
    """
    df = df.copy()
    costs = np.full(len(df), np.nan)
    absolute = np.full(len(df), np.nan)
    for i, row in enumerate(df.itertuples()):
        series = hr.get(row.workout_id)
        if series is None or len(series) < 60:
            continue
        base = float(np.percentile(series, 10))
        a = int(row.start_offset_s) + HR_LAG_S
        b = int(row.start_offset_s + row.duration_s) + HR_LAG_S + 5
        seg = series[min(a, len(series) - 1):min(b, len(series))]
        if len(seg) >= 3:
            mean = float(seg.mean())
            costs[i] = mean - base          # relative: effort within this session
            absolute[i] = mean              # absolute: needed for HR zoning
    df["hr_cost"] = costs
    df["hr_abs"] = absolute

    return _set_stats(df)


def _set_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Set-level summaries of pace, rest and size.

    Statistics use the set, not the rep: a set pools every rep of the same
    distance, which is far more lengths to estimate a median and spread from.
    Recomputed after any repair, since a corrected pace changes every one of them.
    """
    df = df.copy()

    # How slow a set is only means something against the day it was swum. This
    # swimmer's freestyle pace runs from 17 to 25 s per 25 yd over the history, so
    # the same 36 s length is a kick on one day and nothing unusual on another.
    # The 15th percentile of the workout's own lengths stands in for its freestyle
    # pace — freestyle is the fastest thing in the practice and much the most of
    # it — and the 15th rather than the minimum because the minimum here is
    # routinely a missed wall, which would drag the reference impossibly fast.
    free = df.groupby("workout_id")["pace_s"].transform(
        lambda s: s.quantile(0.15))
    df["free_ref_s"] = free.where(free > 0)

    grp = df.groupby(["workout_id", "set_id"])["pace_s"]
    df["set_median_pace_s"] = grp.transform("median")
    df["set_size"] = df.groupby(["workout_id", "set_id"])["idx"].transform("size")
    df["set_cv"] = grp.transform(lambda s: s.std() / s.mean() if s.mean() else 0.0)
    df["pace_rel"] = df["pace_s"] / df["set_median_pace_s"]
    df["rep_duration_s"] = df.groupby(
        ["workout_id", "rep_id"])["duration_s"].transform("sum")

    # Rest is a property of the boundary between reps, so it is read once per rep
    # — from the first length of each — and not averaged over the zeros that sit
    # between the lengths inside a rep.
    rep_first = df.drop_duplicates(["workout_id", "rep_id"])
    set_rest = (rep_first.groupby(["workout_id", "set_id"])["rest_before_s"]
                .median().rename("set_rest_s"))
    # Recomputed, not merged alongside: this runs a second time after a repair,
    # and a merge onto an existing column would silently produce _x/_y suffixes.
    df = df.drop(columns=["set_rest_s"], errors="ignore")
    df = df.merge(set_rest, on=["workout_id", "set_id"], how="left")
    df["set_rest_s"] = df["set_rest_s"].fillna(0.0)
    df["set_pace_ratio"] = df["set_median_pace_s"] / df["free_ref_s"]
    return df


# --- learning + classification ---------------------------------------------
def learn_params(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Estimate the swimmer's own reference points from their whole history.

    These are population statistics of this one swimmer, not hard-coded constants,
    which is what lets the classifier work for a swimmer whose stroke speeds don't
    follow the usual ordering.
    """
    pace = df["pace_s"].dropna()
    cost = df["hr_cost"].dropna()
    if pace.empty:
        return {}
    fast = float(pace.quantile(0.30))          # the freestyle-dominated mode

    # Rest is learned per SET, not per length: a set is one decision the swimmer
    # made about how much recovery the work needed, and repeating it once per
    # length would weight long sets out of proportion.
    sets = (df.drop_duplicates(["workout_id", "set_id"])["set_rest_s"].dropna()
            if "set_rest_s" in df.columns else pd.Series(dtype=float))
    # Percentiles of the SUPPORT work specifically, so a kick set can be placed
    # against other kick sets rather than against the practice as a whole. Read
    # off the pace ratio rather than off the classifier's output, because this
    # runs before the classifier: everything at or past the kick ratio is support
    # work by definition of that threshold, which is enough to describe the
    # population without needing to know which is kick and which is drill.
    support = (df[df["set_pace_ratio"] >= KICK_PACE_RATIO]
               if "set_pace_ratio" in df.columns else df.iloc[0:0])
    support_cost = support["hr_cost"].dropna() if len(support) else pd.Series(dtype=float)
    support_sets = (support.drop_duplicates(["workout_id", "set_id"])["set_rest_s"]
                    .dropna() if len(support) and "set_rest_s" in support.columns
                    else pd.Series(dtype=float))

    return {
        "_global": {
            "pace_p10": float(pace.quantile(0.10)),
            "pace_p30": fast,
            "pace_p50": float(pace.median()),
            "pace_p70": float(pace.quantile(0.70)),
            "pace_p90": float(pace.quantile(0.90)),
            "cost_p33": float(cost.quantile(0.33)) if len(cost) else 0.0,
            "cost_p67": float(cost.quantile(0.67)) if len(cost) else 0.0,
            "rest_p50": float(sets.quantile(0.50)) if len(sets) else 0.0,
            "rest_p80": float(sets.quantile(0.80)) if len(sets) else 0.0,
            "kick_cost_p67": (float(support_cost.quantile(0.67))
                              if len(support_cost) else 0.0),
            "kick_rest_p50": (float(support_sets.quantile(0.50))
                              if len(support_sets) else 0.0),
            "n_obs": float(len(pace)),
        }
    }


def learn_back_breast(df: pd.DataFrame,
                      labels: dict[tuple[int, int], str]) -> dict[str, float]:
    """Where this swimmer's backstroke and breaststroke part, from labelled lengths.

    No speed order between the two is assumed — that was settled at the start,
    because his backstroke may be slower than his breaststroke. Labels measure it
    instead: the median pace of each, as a multiple of the day's freestyle, and
    the split halfway between. On the first three annotated workouts (9/25, 9/28,
    9/30) back ran 1.32 and breast 1.27, back the slower in two of the three.

    Heart-rate cost, which the unlabelled rule reads, did not separate them on
    those lengths at all (medians 39 and 40 bpm above baseline). Recent sessions
    all sit above the history's 67th cost percentile, so that rule called every
    slow length backstroke. Empty until each stroke has enough labels.
    """
    if df.empty or not labels or "free_ref_s" not in df.columns:
        return {}
    key = list(zip(df["workout_id"].astype(int), df["idx"].astype(int)))
    truth = pd.Series([labels.get(k) for k in key], index=df.index)
    ratio = df["pace_s"] / df["free_ref_s"]
    back = ratio[truth == "backstroke"].dropna()
    breast = ratio[truth == "breaststroke"].dropna()
    if min(len(back), len(breast)) < BACK_BREAST_MIN_LABELS:
        return {}
    mb, mr = float(back.median()), float(breast.median())
    if mb == mr:
        return {}
    return {"split": (mb + mr) / 2, "back_slower": float(mb > mr),
            "n_back": float(len(back)), "n_breast": float(len(breast))}


def support_class(pace_ratio: float) -> str:
    """Name work already known not to be a stroke: kick, drill, or neither.

    Only the ratio is consulted. Heart rate cannot help here — across this
    history HR cost FALLS as the work gets slower (22 bpm above baseline at 1.2x
    freestyle pace, 14 at 1.65x), because the slow work in it is aerobic kick and
    technique rather than the brutal kick sets the cost axis would separate. Rest
    cannot help either: both are taken on short rest, which is how they were
    identified as support work in the first place.
    """
    if not np.isfinite(pace_ratio) or pace_ratio <= 0:
        return "other"
    if pace_ratio >= KICK_PACE_RATIO:
        return "kick"
    if pace_ratio >= DRILL_PACE_RATIO:
        return "drill"
    return "other"


def support_effort(hr_cost: float, rest: float,
                   params: dict[str, dict[str, float]]) -> str | None:
    """How hard a kick or drill set was, against this swimmer's own support work.

    Not a stroke and not offered as one. Which stroke's kick a set was cannot be
    recovered from this data — the history holds no medley-order kick to read an
    order off, and the one other structural route, a kick rep sitting beside the
    stroke it belongs to, turned out to be contaminated: 46 of 290 support reps
    have a same-distance stroke neighbour and nearly all of those neighbours are
    breaststroke 25s, which is the classifier flipping between two labels that
    overlap in pace rather than a swimmer alternating kick and swim.

    What the data does support is how hard the set was, and the two signals agree
    with each other: across this swimmer's kick sets, heart-rate cost rises with
    the rest taken (r = 0.25) and falls as the set gets slower (r = -0.32). An
    expensive kick set on long rest is a kick set being worked; a cheap one on
    short rest is aerobic. Both thresholds are this swimmer's own percentiles.
    """
    g = params.get("_global", {})
    c67, r50 = g.get("kick_cost_p67", 0.0), g.get("kick_rest_p50", 0.0)
    if not c67 or not np.isfinite(hr_cost):
        return None
    if hr_cost >= c67 and (not r50 or rest >= r50):
        return "effort"
    return "aerobic"


def classify(df: pd.DataFrame, params: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Assign a class and a confidence to every length.

    Deliberately transparent rules over learned axes rather than an opaque
    clustering: each decision is auditable, and `undetermined` is used honestly
    wherever the evidence genuinely doesn't separate two classes.

    Three axes, not two. Pace and heart-rate cost separate most of the field, but
    they leave butterfly and backstroke overlapping — both are slow and expensive.
    **Rest** is what parts them. Rest is a decision the swimmer makes about how
    much recovery the work needs, so a set that bought unusually long rest was
    unusually hard for its distance, and butterfly buys more rest than anything
    else at the same pace. Set size is used differently: it does not name a
    stroke, it says how much to trust the set statistics the other rules rest on.
    """
    g = params.get("_global", {})
    p30, p50, p70, p90 = (g.get("pace_p30", 24), g.get("pace_p50", 27),
                          g.get("pace_p70", 30), g.get("pace_p90", 35))
    c33, c67 = g.get("cost_p33", 0.0), g.get("cost_p67", 0.0)
    r50, r80 = g.get("rest_p50", 0.0), g.get("rest_p80", 0.0)
    have_rest = r80 > 0
    bb = params.get("_back_breast") or {}
    # Freestyle is the majority stroke, so it is the default hypothesis. Another
    # stroke is only called on positive evidence; where the evidence is weak the
    # answer is `undetermined` rather than a coin flip dressed up as a result.

    out, conf, effort = [], [], []
    for r in df.itertuples():
        pace, cost, cv = r.pace_s, r.hr_cost, r.set_cv
        rest = getattr(r, "set_rest_s", 0.0)
        size = getattr(r, "set_size", 0)
        support = support_class(getattr(r, "set_pace_ratio", float("nan")))
        long_rest = have_rest and rest >= r80
        # A set of one or two lengths has no usable median or spread, so every
        # rule below that reads a set statistic is reading noise. Say so in the
        # confidence rather than pretending the call is as good as any other.
        trust = 1.0 if size >= 4 else 0.8

        def call(name: str, c: float) -> None:
            out.append(name)
            conf.append(round(c * trust, 3))
            # Only support work gets a character; a butterfly set is described by
            # being butterfly, not by how hard it was for a kick set.
            effort.append(support_effort(cost, rest, params)
                          if name in ("kick", "drill") else None)

        # Drill and kick: a set that is uniformly slow, cheap, and taken on short
        # rest. The rest condition matters — a uniformly slow set that bought long
        # rest is a hard stroke set, not drill, and the old rule called it drill.
        if (size >= 4 and r.set_median_pace_s >= p90 and cv < 0.18
                and not long_rest):
            call(support, 0.74); continue

        # The dominant fast mode is freestyle.
        if pace <= p30:
            call("freestyle", 0.80); continue

        if pace <= p70:
            # Fast-to-typical is freestyle. Heart-rate cost was meant to pick
            # butterfly out of this band, but on the annotated workouts it points
            # the wrong way: hard freestyle (CBAR 200s, descending 100s) runs
            # dearer than his fly here (median 40 vs 36 bpm over baseline), and
            # the rule called 102 free lengths to find 16 fly. Fly in this band
            # is left to the structural readers (medleys, inserts, plans).
            call("freestyle", 0.65)
            continue

        if pace <= p90:
            if np.isnan(cost):
                # No heart rate. Rest alone cannot name a stroke, but a slow set
                # on short rest is far more likely aerobic work than a race stroke.
                call(support if have_rest and rest <= r50 else "undetermined", 0.30)
                continue
            if bb:
                if cost >= c67 and long_rest:
                    call("butterfly", 0.42)
                    continue
                # The swimmer's own annotated lengths say which of the two is
                # slower and where they part; see `learn_back_breast`.
                ratio = pace / r.free_ref_s if getattr(r, "free_ref_s", 0) else np.nan
                if not np.isfinite(ratio):
                    call("undetermined", 0.33)
                elif (ratio >= bb["split"]) == bool(bb["back_slower"]):
                    call("backstroke", 0.45)
                else:
                    call("breaststroke", 0.45)
                continue
            if cost >= c67:
                # Slow and expensive: working hard without travelling. Backstroke
                # and butterfly both look like this; the one that bought the most
                # rest is the one that cost the most to swim.
                call("butterfly", 0.42) if long_rest else call("backstroke", 0.48)
            elif cost <= c33:
                # Slow and cheap: the glide phase of breaststroke.
                call("breaststroke", 0.50)
            else:
                call("undetermined", 0.33)
            continue

        # Slower than anything else in the history. Drill, kick, or recovery —
        # unless it bought long rest, in which case it was hard, not easy.
        call("undetermined" if long_rest else support, 0.45)

    df = df.copy()
    df["predicted"] = out
    df["confidence"] = conf
    df["effort"] = effort
    return df


# --- individual medley ------------------------------------------------------
# An IM is the one place where stroke order is known rather than inferred: fly,
# back, breast, free, always in that order. That turns it into a STRUCTURAL
# signal, which is far more reliable here than the per-length classifier — we do
# not need to name each stroke, only to recognise the repeating four-part shape.
IM_ORDER = ("butterfly", "backstroke", "breaststroke", "freestyle")
IM_MIN_ROUNDS = 2          # one four-part round alone is not evidence; see below
# The four legs are four different strokes, so they must differ by more than the
# same stroke varies from round to round — by a clear factor, not a hair. Both
# thresholds are judgment calls, and the detector is sensitive to them: relaxing
# them to 1.5 and 0.08 takes this swimmer's history from 16 rounds to 24, the
# extra ones all marginal. They are set where a leg-to-leg difference is
# unambiguous rather than where the count looks generous.
IM_SEPARATION = 2.0        # positions differ at twice their round-to-round wobble
IM_MIN_SPREAD = 0.12       # and by at least 12%, so a flat freestyle set is out
# A medley covers all four strokes equally, which in a 25 yd pool makes exactly
# three distances. Four 75s share the period-4 shape but total 300, which is not
# an event anyone swims, so requiring a real distance rejects a whole class of
# coincidental matches at no cost.
IM_DISTANCES_YD = (100, 200, 400)

# A rep is collapsed to one stroke only when one label holds more than this share
# of it. Strictly more than half: at exactly half there are two equal claims and
# no reason to prefer either.
MAJORITY = 0.5


@dataclass
class IMRound:
    """One complete fly-back-breast-free cycle."""
    workout_id: int
    set_id: int
    round_no: int
    yards: int
    seconds: float                  # swim time; excludes rest inside a broken round
    continuous: bool                # swum unbroken, or four reps off the wall
    idxs: list[int] = field(default_factory=list)
    splits_s: list[float] = field(default_factory=list)


def _im_signature(values: np.ndarray) -> bool:
    """Does a rounds x 4 matrix of times look like a repeated medley?

    Two things have to hold at once. The four positions must be separated —
    consistently different from each other across rounds, rather than wobbling
    around one number, which is what tells a medley from a set of the same stroke.
    And the fourth position must be the fastest, because freestyle comes last in
    an IM and is the fastest stroke for anyone who would be swimming one.

    Deliberately NOT checked: that the middle two are in any particular order.
    Whether backstroke or breaststroke is the slower of them is a fact about the
    individual swimmer, and assuming it is exactly the assumption this project
    refuses to make elsewhere.
    """
    if values.shape[0] < IM_MIN_ROUNDS:
        return False
    means = values.mean(axis=0)
    if means.min() <= 0 or means.argmin() != 3:
        return False                              # freestyle is not the fastest leg
    if (means.max() - means.min()) / means.mean() < IM_MIN_SPREAD:
        return False                              # four legs too alike to be strokes
    within = float(values.std(axis=0, ddof=0).mean())
    between = float(means.std(ddof=0))
    return between >= IM_SEPARATION * max(within, 1e-6)


def detect_im(df: pd.DataFrame) -> list[IMRound]:
    """Find medley rounds, continuous or broken into four reps.

    Both shapes a swimmer actually writes down are recognised: `4x100 IM`, where
    each rep is an unbroken medley, and `16x25 IM`, where the medley is broken
    across four reps off the wall. In both cases the evidence is the same repeated
    four-part structure, read at the level the repetition happens.

    A SINGLE four-part round is not claimed. Four lengths that happen to descend
    are indistinguishable from one medley on the evidence available, so at least
    two rounds are required and a one-off IM is left unlabelled rather than
    guessed at.
    """
    out: list[IMRound] = []
    if df.empty:
        return out

    for (wid, sid), g in df.groupby(["workout_id", "set_id"]):
        g = g.sort_values("idx")
        pool_yd = float(g["pool_m"].iloc[0]) / 0.9144
        reps = list(g.groupby("rep_id", sort=True))

        # Continuous: every rep is itself a medley, so the four legs are lengths.
        rep_lengths = {len(r) for _, r in reps}
        uniform = len(rep_lengths) == 1
        if uniform and len(reps) >= IM_MIN_ROUNDS:
            n = next(iter(rep_lengths))
            yards = int(round(n * pool_yd))
            if n % 4 == 0 and yards in IM_DISTANCES_YD:
                legs = n // 4          # lengths per stroke, 1 for a 100 in a 25 pool
                matrix = np.array([
                    r["duration_s"].to_numpy().reshape(4, legs).sum(axis=1)
                    for _, r in reps])
                if _im_signature(matrix):
                    for i, (_, r) in enumerate(reps, start=1):
                        out.append(IMRound(
                            workout_id=int(wid), set_id=int(sid), round_no=i,
                            yards=yards,
                            seconds=float(r["duration_s"].sum()), continuous=True,
                            idxs=[int(x) for x in r["idx"]],
                            splits_s=[float(x) for x in matrix[i - 1]]))
                    continue

        # Broken: each rep is one leg, so four consecutive reps make a round. The
        # rep count must be an exact multiple of four — a medley set is written as
        # 4, 8 or 12 reps, and truncating a 9x50 down to its first eight to make
        # the shape fit is fitting the data to the hypothesis. That rule alone
        # removed both broken rounds this swimmer's history appeared to contain.
        if uniform and len(reps) >= 4 * IM_MIN_ROUNDS and len(reps) % 4 == 0:
            times = np.array([float(r["duration_s"].sum()) for _, r in reps])
            n_rounds = len(times) // 4
            matrix = times.reshape(n_rounds, 4)
            rep_yd = int(round(len(reps[0][1]) * pool_yd))
            if rep_yd * 4 in IM_DISTANCES_YD and _im_signature(matrix):
                for i in range(n_rounds):
                    members = reps[i * 4:(i + 1) * 4]
                    out.append(IMRound(
                        workout_id=int(wid), set_id=int(sid), round_no=i + 1,
                        yards=rep_yd * 4, seconds=float(matrix[i].sum()),
                        continuous=False,
                        idxs=[int(x) for _, r in members for x in r["idx"]],
                        splits_s=[float(x) for x in matrix[i]]))
    return out


def enforce_rep_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """One unbroken swim is one stroke.

    A rep is defined by having no rest in it, and a swimmer cannot change stroke
    without stopping at a wall. So a single length called butterfly in the middle
    of a continuous 1250 freestyle is not a stroke change — it is a length whose
    pace and heart rate happened to drift into another cluster.

    Left alone, those strays are invisible in the set table (which reports the
    majority) and glaring in the stroke mix (which counts every length), so the
    two disagree: one workout showed 175 yards of butterfly with no butterfly set
    in it. Collapsing each rep to its majority makes the two views arithmetically
    consistent, and removes a class of error the per-length rules cannot see
    because they have no notion of "the swim this length belongs to".

    Reps with a recognised medley pattern are exempt, and they are the reason the
    exemption cannot be phrased as "medleys". Several strokes in one unbroken swim
    is exactly what a medley window IS — a 150 of back/breast/free changes stroke
    twice without stopping — and `patterns` identifies those structurally, from
    the leg times, rather than from the labels this function is reconciling.
    Collapsing one to its majority would erase the very thing that was detected.
    """
    if df.empty or "rep_id" not in df.columns:
        return df
    df = df.copy()
    predicted = df["predicted"].to_numpy(dtype=object)
    confidence = df["confidence"].to_numpy(dtype=float)
    medleys: list[np.ndarray] = []

    for _, g in df.groupby(["workout_id", "rep_id"], sort=False):
        if "im_continuous" in g.columns and g["im_continuous"].any():
            continue
        if "mixed_rep" in g.columns and g["mixed_rep"].any():
            continue
        if g["predicted"].nunique() <= 1:
            continue
        # Majority wins; a tie goes to whichever label the rules were surer of,
        # which is the only further evidence available.
        counts = g.groupby("predicted")["confidence"].agg(["size", "mean"])
        winner = counts.sort_values(["size", "mean"], ascending=False).index[0]

        # One exemption, and it is narrow. A lone 100 IM is four lengths, one of
        # each stroke — no label above 25%. Structural detection needs two rounds
        # to claim a medley, so a medley swum once arrives here unmarked, and
        # collapsing it on a 25% plurality erased a real four-stroke swim to
        # invent a fake one-stroke one. A rep holding all four strokes in exactly
        # equal measure is a medley, not a rep with strays in it.
        if _looks_like_a_medley(g):
            medleys.append(g.index.to_numpy())
            continue
        rows = g.index.to_numpy()
        positions = df.index.get_indexer(rows)
        predicted[positions] = winner
        # The rep is only as certain as the lengths that agreed on it.
        confidence[positions] = float(counts.loc[winner, "mean"]
                                      * counts.loc[winner, "size"] / len(g))

    df["predicted"] = predicted
    df["confidence"] = confidence.round(3)

    # Marked as a medley so every later view agrees: the set table names it IM
    # rather than one of its legs, the personal bests rank it against medleys
    # instead of freestyle, and the stroke mix and the table still reconcile —
    # a medley is four strokes in equal measure by definition, which is exactly
    # what these lengths are.
    if medleys:
        if "im_continuous" not in df.columns:
            df["im_continuous"] = False
        df.loc[np.concatenate(medleys), "im_continuous"] = True
    return df


def _looks_like_a_medley(g: pd.DataFrame) -> bool:
    """All four strokes, in equal measure, across one unbroken swim.

    Deliberately strict. Anything looser would exempt ordinary noisy reps from
    the rule this function exists to make room for, and the cost of a false
    positive here is a rep permanently mislabelled as a medley.
    """
    n = len(g)
    if n % 4 or n < 4:
        return False
    counts = g["predicted"].value_counts()
    return (len(counts) == 4 and set(counts.index) == set(IM_ORDER)
            and (counts == n // 4).all())


def label_im(df: pd.DataFrame, rounds: list[IMRound]) -> pd.DataFrame:
    """Overwrite predictions inside a medley round with the known stroke order.

    Where a round is identified the strokes are no longer inferred — the order is
    what makes it a medley — so these labels carry higher confidence than anything
    the pace/cost rules produce.
    """
    df = df.copy()
    df["im_continuous"] = False
    if not rounds:
        return df
    labels: dict[tuple[int, int], str] = {}
    continuous: set[tuple[int, int]] = set()
    for rnd in rounds:
        per_leg = max(1, len(rnd.idxs) // 4)
        for pos, stroke in enumerate(IM_ORDER):
            for idx in rnd.idxs[pos * per_leg:(pos + 1) * per_leg]:
                labels[(rnd.workout_id, idx)] = stroke
        if rnd.continuous:
            continuous.update((rnd.workout_id, i) for i in rnd.idxs)
    key = list(zip(df["workout_id"], df["idx"]))
    hit = [k in labels for k in key]
    df.loc[hit, "predicted"] = [labels[k] for k in key if k in labels]
    df.loc[hit, "confidence"] = 0.85
    # A rep that is a whole medley is not a rep of any one stroke, so it must not
    # compete for the 100 backstroke best just because backstroke was its mode.
    # A leg of a BROKEN medley is a genuine 25 off the wall and stays eligible.
    df["im_continuous"] = [k in continuous for k in key]
    return df


def read_structure(df: pd.DataFrame, params: dict, ratios: dict[str, float],
                   readings: dict, trains: list, im: list,
                   anchors: list[dict] | None = None) -> tuple[pd.DataFrame, list]:
    """Write every whole-rep reading over the per-length guesses.

    `analyze` and `report.classified_lengths` both call this, so the stored
    predictions and the card cannot describe different swims.
    """
    from . import blocks as blk
    from . import inserts as ins
    from . import patterns as pat
    from . import plan as plan_
    from . import sendoff

    # Freestyle with single-length stroke inserts is read before the medley
    # matcher's guesses land, and wins over them: an unbroken 200 of
    # `75 FR + 25 Fly + 75 FR + 25 BK` otherwise reads as a 200 IM in 50s.
    found = ins.detect_inserts(df)
    # ...and so is a swim of whole legs of free and one other stroke (`75 Back/
    # 150 Free/75 Back`), which is too much of the other stroke to be inserts.
    blocked = blk.detect_blocks(df, params, skip={(r.workout_id, r.rep_id) for r in found})
    # ...and a set that hands free over to one other stroke a length per rep
    # (`100 free, 75/25 back, 50/50, 25/75`), read as a set; see `blocks`.
    blocked += blk.detect_progressions(
        df, params, skip={(r.workout_id, r.rep_id) for r in [*found, *blocked]},
        planned=set(readings))
    patterns_ = pat.detect_patterns(df, ratios, anchors)
    matches = blk.without_blocks(ins.without_inserts(plan_.without_planned(
        patterns_, readings), found), blocked)
    # A ladder that lost a rung to anything above (a block reading, the plan) is
    # no ladder: drop all of it. 2026-12-11's progression set took the "100 IM"
    # peak of a ladder read from warm-up lengths 2-11, leaving fly/back rungs.
    kept = {id(m) for m in matches}
    lost = {(m.workout_id, m.block) for m in patterns_
            if m.source == "ladder" and id(m) not in kept}
    matches = [m for m in matches if (m.workout_id, m.block) not in lost]
    # An odd/even reading of a send-off train outranks both: it reads the rep
    # boundaries Polar missed, which the medley windows were matched across.
    parity = sendoff.read_parity(df, trains, ratios)
    matches = sendoff.without_trains(matches, parity)
    # Off the clock, a set whose reps alternate shape (`odd free / even fly-back`,
    # `100 fly/back, 100 breast/free`) is read only in reps nothing above took.
    from . import alternation
    claimed = {(int(m.workout_id), int(i)) for m in matches for i in m.idxs}
    claimed |= {(int(r.workout_id), int(i)) for r in [*found, *blocked, *parity]
                for i in r.idxs}
    alternating = alternation.read_alternation(df, claimed, set(readings), params)
    parity = parity + alternating
    # Only now is it known which reps nothing else read, and which whole medleys
    # the day holds to measure a broken one against.
    read = [*matches, *(pat.PatternMatch(r.workout_id, r.rep_id, 0, (), 1, [], r.idxs,
                                         0.0, 0.0, 0.0, "")
                        for r in [*found, *blocked])]
    matches = matches + plan_.without_planned(pat.detect_broken(df, read, im), readings)
    df = pat.label_patterns(df, matches)
    df = ins.label_inserts(df, found)
    df = blk.label_blocks(df, blocked)
    df = sendoff.label_parity(df, parity)
    return df, matches


def analyze(engine: Engine, workout_id: int | None = None,
            persist: bool = True) -> AnalysisResult:
    """Run the full analysis and, by default, persist model and predictions."""
    from . import db

    df = load_lengths(engine, workout_id, keep_excluded=True)
    if df.empty:
        return AnalysisResult()

    # Drop what was not swimming before anything is computed from it: a 15 s
    # "length" at the wall would otherwise set the day's fast pace, start a set,
    # and be classified. Automatic calls are re-derived on every run; the
    # swimmer's own exclusions are kept.
    ids = sorted(int(w) for w in df["workout_id"].unique())
    hr = load_hr(engine, ids)
    junk = detect_junk(assign_sets(df), hr)
    if persist:
        db.save_auto_excluded(engine, ids, junk)
    gone = set(junk) | set(db.load_excluded(engine, ids))
    if gone:
        df = df[[(w, i) not in gone for w, i in zip(df["workout_id"], df["idx"])]].copy()
    if df.empty:
        return AnalysisResult()

    # A written workout, where the swimmer supplied one, re-cuts reps and sets
    # along the plan before anything is computed from them. See `plan`.
    from . import plan as plan_
    from . import patterns as pat
    prior_ratios = pat.from_params(db.load_model_params(engine))
    df = assign_sets(df)
    readings = plan_.load_readings(engine, df, prior_ratios)
    df = plan_.restructure(df, readings)
    # Where there is no plan, a set swum on a send-off still has a clock in it,
    # and the clock says where reps start when Polar logged no rest. See `sendoff`.
    from . import sendoff
    trains = sendoff.find_trains(df[~df["workout_id"].isin(list(readings))])
    df = sendoff.recut(df, trains)
    df = sendoff.split_folded(df, set(readings), trains)
    df = add_features(df, hr)

    # Repair first, then classify. An uncorrected merge carries a doubled time and
    # would be classified on a pace nobody swam, which is the whole reason the
    # correction has to land before the classifier sees the data.
    repairs = plan_.merge_repairs(detect_repairs(df), plan_.repairs(readings, df))
    df = apply_repairs(df, repairs)

    # Learn from the whole history so a single-workout run still uses good
    # estimates, then classify only what was asked for.
    if workout_id is None:
        full, full_readings = df, readings
    else:
        full = assign_sets(load_lengths(engine))
        full_readings = plan_.load_readings(engine, full, prior_ratios)
        full = plan_.restructure(full, full_readings)
        full = add_features(
            full, load_hr(engine, sorted(full["workout_id"].unique().tolist())))
        full = apply_repairs(full, plan_.merge_repairs(
            detect_repairs(full), plan_.repairs(full_readings, full)))
    params = learn_params(full)
    from . import db as _db
    bb = learn_back_breast(full, {**plan_.labels(full_readings), **_db.load_labels(engine)})
    if bb:
        params["_back_breast"] = bb
    df = classify(df, params)

    # Medley rounds are recognised structurally, so their strokes are known rather
    # than inferred and they overwrite whatever the pace/cost rules guessed.
    im = detect_im(df)
    df = label_im(df, im)

    # The per-stroke reference is learned from the whole history for the same
    # reason the pace thresholds are: a single workout rarely contains enough
    # medleys to measure four strokes against each other.
    ratios = pat.learn_ratios(full)
    params.update(pat.as_params(ratios))

    # Corrections train the model and then override it. Fitting happens here,
    # over the whole history in one pass, and the result is written to
    # `model_params` so every later view loads it instead of refitting.
    from . import learn
    labels = db.load_labels(engine)
    # A planned stroke is ground truth for training too, once there is enough of
    # it to be balanced (see `plan.training_labels`); a hand correction wins
    # where both exist.
    training = {**plan_.training_labels(full_readings), **labels}
    gate: dict = {}
    if training:
        fitted = learn.fit(full if workout_id is None else df, training)
        if fitted.is_usable():
            if workout_id is None:
                ruled = df
            else:
                ruled = classify(full, params)
                ruled = label_im(ruled, detect_im(ruled))
            gate = learn.beats_rules(ruled, training)
            if gate["use"]:
                params.update(fitted.as_params())
                df = learn.apply(df, fitted)
    # Medley patterns land after the fitted model, not before it. The model is a
    # per-length pace/cost classifier and the pattern is a structural reading of a
    # whole rep, so where they disagree the structure is the better evidence — and
    # `learn.apply` would otherwise overwrite a recognised 150 back/breast/free
    # one length at a time.
    df, matches = read_structure(df, params, ratios, readings, trains, im,
                                 pat.find_anchors(full))

    # After every automatic step and before the swimmer's own word: a rep is one
    # stroke, but a correction may say otherwise and must still win.
    df = label_too_fast(split_support_by_hr(enforce_rep_consistency(df)))
    df = plan_.apply_labels(df, plan_.labels(readings), plan_.shapes(readings))
    df = learn.apply_labels(df, labels)

    kinds = {(r.workout_id, r.idx): r.kind for r in repairs}
    rows = [dict(workout_id=int(r.workout_id), idx=int(r.idx),
                 predicted=r.predicted, confidence=float(r.confidence),
                 method="pace_cost_rest_v2", set_id=int(r.set_id),
                 length_factor=float(r.length_factor),
                 pattern=getattr(r, "pattern", None),
                 repair_kind=kinds.get((r.workout_id, r.idx)),
                 inferred_split=int(kinds.get((r.workout_id, r.idx)) == "merged"))
            for r in df.itertuples()]

    if persist:
        db.save_model_params(engine, params)
        db.save_predictions(engine, rows)

    return AnalysisResult(predictions=rows, params=params, repairs=repairs,
                          im_rounds=im, stroke_patterns=matches, n_lengths=len(df),
                          model_gate=gate)
