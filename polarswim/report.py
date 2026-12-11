"""Reporting over a date range.

pandas does the aggregation here because the shape of the work — group by set, by
workout, by month; resample; pivot stroke mix — is exactly what it is for, and the
resulting code is far shorter and clearer than the equivalent SQL plus manual
reshaping.

`sets_for_workout` is the shared derivation used by the Unicode card, the AI
review, and the web UI, so all three describe a workout identically.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Engine

from . import analyze
from .models import workouts


def workout_headers(engine: Engine, start: dt.date | None = None,
                    end: dt.date | None = None,
                    pool_only: bool = True) -> pd.DataFrame:
    stmt = sa.select(workouts)
    if pool_only:
        stmt = stmt.where(workouts.c.n_lengths > 0)
    if start:
        stmt = stmt.where(workouts.c.start_time >= start.isoformat())
    if end:
        stmt = stmt.where(workouts.c.start_time <= end.isoformat() + "T23:59:59")
    with engine.connect() as c:
        heads = pd.DataFrame(c.execute(
            stmt.order_by(workouts.c.start_epoch)).mappings().all())
    if heads.empty:
        return heads
    from . import db
    trimmed = {w for w, _ in db.load_excluded(engine, heads["id"].tolist())}
    if not trimmed:
        return heads
    return pd.DataFrame([trim_header(engine, r) if r["id"] in trimmed else r
                         for r in heads.to_dict("records")])


def excluded_trim(engine: Engine, workout_id: int) -> dict | None:
    """What leaving out the lengths that were not swimming takes off a workout.

    `lead_s` is the clock before the first real length, when what filled it was
    junk: the watch was running but the swim had not started.
    """
    from . import db
    from .models import lengths
    gone = db.load_excluded(engine, [workout_id])
    if not gone:
        return None
    with engine.connect() as c:
        rows = c.execute(sa.select(lengths.c.idx, lengths.c.start_offset_s)
                         .where(lengths.c.workout_id == workout_id)).all()
    kept = [t for i, t in rows if (workout_id, i) not in gone]
    first = min(kept) if kept else 0.0
    lead = any(t < first for i, t in rows if (workout_id, i) in gone)
    return {"lengths": len(gone), "lead_s": float(first) if lead else 0.0}


def trim_header(engine: Engine, head: dict) -> dict:
    """A workout's totals without the lengths that were not swimming.

    Polar's distance, clock and average heart rate all count the fiddling at the
    wall. Distance loses the excluded lengths; clock and heart rate start at the
    first real length when junk filled the time before it.
    """
    t = excluded_trim(engine, int(head["id"]))
    if not t:
        return head
    import numpy as np
    from .models import hr_samples
    head = dict(head)
    n = head.get("n_lengths") or 0
    pool_m = head.get("pool_length_m") or ((head.get("distance_m") or 0) / n if n else 0)
    head["distance_m"] = max(0.0, (head.get("distance_m") or 0) - t["lengths"] * pool_m)
    head["n_lengths"] = max(0, n - t["lengths"])
    if t["lead_s"]:
        head["duration_s"] = max(0.0, (head.get("duration_s") or 0) - t["lead_s"])
        with engine.connect() as c:
            hr = np.array([r[0] for r in c.execute(
                sa.select(hr_samples.c.hr).where(sa.and_(
                    hr_samples.c.workout_id == head["id"],
                    hr_samples.c.t_s >= t["lead_s"])))], dtype=float)
        if len(hr):
            head["avg_hr"] = int(round(float(hr.mean())))
    head["trim_s"] = t["lead_s"]
    return head


def classified_lengths(engine: Engine, workout_id: int | None = None,
                       params: dict | None = None) -> pd.DataFrame:
    """Lengths with sets, features and predictions attached."""
    df = analyze.load_lengths(engine, workout_id)
    if df.empty:
        return df
    from . import db
    from . import plan as plan_
    from . import patterns as pat
    stored = db.load_model_params(engine)
    df = analyze.assign_sets(df)
    readings = plan_.load_readings(engine, df, pat.from_params(stored))
    df = plan_.restructure(df, readings)
    from . import sendoff
    trains = sendoff.find_trains(df[~df["workout_id"].isin(list(readings))])
    df = sendoff.recut(df, trains)
    df = sendoff.split_folded(df, set(readings), trains)
    hr = analyze.load_hr(engine, sorted(df["workout_id"].unique().tolist()))
    df = analyze.add_features(df, hr)
    # Repairs are applied here too, so the card, the image and the web UI all
    # describe the swim with the same corrected paces the classifier used.
    df = analyze.apply_repairs(df, plan_.merge_repairs(
        analyze.detect_repairs(df), plan_.repairs(readings, df)))
    if params is None:
        params = stored or analyze.learn_params(df)
    df = analyze.classify(df, params)
    im = analyze.detect_im(df)
    df = analyze.label_im(df, im)

    # Order matters and is the whole contract. The fitted model may improve on the
    # rules; the swimmer's corrections outrank everything, including the model
    # that was trained on them. The model is loaded, not fitted — fitting happens
    # once, in `analyze`, over every labelled length there is.
    from . import learn
    model = learn.from_params(params)
    if model.is_usable():
        df = learn.apply(df, model)

    # Whole-rep readings, after the model and before the corrections, by the same
    # code `analyze` runs. The ratios are LOADED, not relearned: measuring them
    # needs every medley in the history, and rendering one workout must not pay for
    # a full-database pass.
    df, _ = analyze.read_structure(df, params, pat.from_params(params), readings,
                                   trains, im)

    df = analyze.label_too_fast(analyze.split_support_by_hr(
        analyze.enforce_rep_consistency(df)))
    df = plan_.apply_labels(df, plan_.labels(readings), plan_.shapes(readings))
    df = learn.apply_labels(df, db.load_labels(engine, workout_id))
    return correct_wall_time(df)


# Polar's clock appears to run on while the swimmer is at the wall. Across 1,836
# freestyle reps of two or more lengths, the first length read a median 1.6 s
# slower than the second, and a hand-timed 200 on 2026-09-28 read 10 s long.
#
# How much depends on the length. Heart rate gives a check that does not use
# Polar's walls: over about 450 stops and 700 starts on free swims, the heart-rate
# peak moved 0.59 s earlier per extra second in the last length, and the low moved
# 0.52-0.67 s later per extra second in the first. So roughly 60% of a long first
# or last length looks like wall time, and that share is what is moved into rest.
#
# "Long" needs something to be long against: the same stroke in the middle of the
# same swim, or, where a plan or a correction names the stroke, that stroke's
# mid-swim lengths that day. Detector-named medley lengths get neither, because a
# slow one may simply be another stroke. Short free swims have no middle, so they
# keep the flat estimate. Easing off or easing in looks the same to heart rate and
# none of this has met a stopwatch, so these are estimates: they change times shown,
# never strokes (this runs after every stroke is decided), and rankings keep
# Polar's recorded times.
#
# 2026-12-06 put times on it: from memory he gave 6:30 / 4:55 x2 / 3:12 3:12 3:16 /
# 1:27 then <=1:32 / 50s of 42-45 s for a main set Polar read at 6:32 / 5:01 4:58 /
# 3:17 3:14 3:18 / 1:33-1:38 / 46-50 s. That error is about 4 s a rep whatever the
# distance, so it sits at the rep's ends, and a first length that only matched the
# middle ones still carried it. A length off a push is FASTER than one that started
# with a turn, so a first length is held to the middle less PUSH_OFF_S, and all of
# what it holds beyond that is wall time. With a 2-length rep there is no middle,
# so the same set's later lengths stand in. Fitted on that one day: error per rep
# against his times fell from 2.9 s to 1.4 s.
FIRST_LENGTH_ESTIMATE_S = 1.6
PUSH_OFF_S = 2.0                 # a first length's head start over a mid-swim one
WALL_TIME_SHARE = 0.6            # of a long LAST length's excess
WALL_MAX_CUT_S = 6.0             # most wall time a first length gives up in full
WALL_MIN_EXCESS_S = 0.8          # Polar records in 0.8 s steps; less is noise
RESPLIT_MAX_LOG = 0.25           # factor within 0.78-1.28: a re-split, still one length
WALL_MIN_IN_SET = 3              # later lengths of the stroke in the set, for short reps
WALL_MIN_IN_REP = 2              # mid-swim lengths of the stroke in the same swim
WALL_MIN_IN_DAY = 3              # ...or that day, for a stroke the swimmer named


def correct_wall_time(df: pd.DataFrame) -> pd.DataFrame:
    """Move estimated wall time out of first and last lengths and into rest.

    `wall_time_estimated` marks the lengths changed. Polar's own record stays in
    `duration_observed_s` and `pace_recorded_s`, which is what rankings read.
    """
    df = df.copy()
    df["duration_observed_s"] = df["duration_s"]
    df["pace_recorded_s"] = df["pace_s"]
    df["wall_time_estimated"] = False
    if df.empty:
        return df
    df = _apply_plan_times(df)
    s = df.sort_values(["workout_id", "idx"])
    for col, default in (("rest_hidden", False), ("length_factor", 1.0),
                         ("label_source", "rules"), ("plan_timed", False)):
        if col not in s.columns:
            s = s.assign(**{col: default})
    cuts: dict = {}
    rest_add: dict = {}
    for _, g in s.groupby("workout_id", sort=False):
        ix = g.index.to_numpy()
        rep = g["rep_id"].to_numpy()
        dur = g["duration_s"].to_numpy(dtype=float)
        start = g["start_offset_s"].to_numpy(dtype=float)
        stroke = g["predicted"].to_numpy(dtype=object)
        factor = g["length_factor"].to_numpy(dtype=float)
        hidden = (g["rest_hidden"].fillna(False).to_numpy(dtype=bool)
                  | g["plan_timed"].fillna(False).to_numpy(dtype=bool))
        # A lone record the plan says held more than one length (12/11: one
        # 52.8 s record, planned as a 50) is measured against that many usual
        # lengths, not against one: as a slow 25 it lost 17 s to "wall time".
        held = np.ones(len(g))
        if "plan_yards" in g.columns and "rep_lengths" in g.columns:
            yd = g["pool_m"].to_numpy(dtype=float) / 0.9144
            n = np.round(g["plan_yards"].to_numpy(dtype=float) / yd)
            lone = (g["rep_lengths"].to_numpy() == 1) & np.isfinite(n) & (n > 1)
            held[lone] = n[lone]
        named_by_him = g["label_source"].isin(["plan", "corrected"]).to_numpy()
        gap = start[1:] - (start[:-1] + dur[:-1])
        off_stop = np.r_[True, gap > analyze.REST_GAP_S]
        to_stop = np.r_[gap > analyze.REST_GAP_S, True]
        first = np.r_[True, rep[1:] != rep[:-1]]
        last = np.r_[rep[1:] != rep[:-1], True]
        # A plan re-split (factor near 1) only spread a lopsided swim's time
        # evenly; Polar's records are still one length each. Merges (2, 3) and
        # false splits (0.5) are not.
        clean = ~hidden & (np.abs(np.log(factor)) < RESPLIT_MAX_LOG) & np.isin(
            stroke.astype(str), analyze.NAMED_STROKES)
        inner = clean & ~first & ~last
        sets = (g["set_id"].to_numpy() if "set_id" in g.columns
                else np.full(len(g), None, dtype=object))
        in_rep: dict = {}
        in_day: dict = {}
        in_set: dict = {}
        for i in np.flatnonzero(inner):
            in_rep.setdefault((rep[i], stroke[i]), []).append(dur[i])
            if named_by_him[i]:
                in_day.setdefault(stroke[i], []).append(dur[i])
        # Every length after a rep's first, for reps too short to have a middle.
        for i in np.flatnonzero(clean & ~first):
            if sets[i] is not None and not pd.isna(sets[i]):
                in_set.setdefault((sets[i], stroke[i]), []).append(dur[i])

        def usual(i: int) -> float | None:
            same = in_rep.get((rep[i], stroke[i]), [])
            if len(same) >= WALL_MIN_IN_REP:
                return float(np.median(same))
            later = in_set.get((sets[i], stroke[i]), [])
            if len(later) >= WALL_MIN_IN_SET:
                return float(np.median(later))
            day = in_day.get(stroke[i], [])
            if named_by_him[i] and len(day) >= WALL_MIN_IN_DAY:
                return float(np.median(day))
            return None

        for i in range(len(g)):
            at_start = first[i] and off_stop[i]
            at_end = last[i] and to_stop[i]
            if hidden[i] or not (at_start or at_end):
                continue
            base = usual(i) if clean[i] else None
            # A sprint among easy reps of the same distance: the set's later
            # lengths are the easy ones, and against them nothing in the sprint
            # looks long (12/7: 20.0 20.8 and 22.4 19.2 in a set whose other
            # free lengths ran 24-26 s). With no middle of its own, the rep's
            # other length is the better reference when it is the faster one.
            other = _rep_end(rep, i, at_start)
            if (base is not None and at_start and other is not None
                    and len(in_rep.get((rep[i], stroke[i]), [])) < WALL_MIN_IN_REP
                    and clean[other] and stroke[other] == stroke[i]
                    and dur[other] < base):
                base = float(dur[other])
            if base is not None:
                base *= held[i]
                if at_start:
                    # All of a normal first length's excess, but no more than a
                    # wall's worth: a far longer one (a missed wall, a folded
                    # break) keeps the share heart rate measured.
                    excess = dur[i] - (base - PUSH_OFF_S)
                    cut = max(min(excess, WALL_MAX_CUT_S),
                              WALL_TIME_SHARE * (dur[i] - base))
                else:
                    excess = dur[i] - base
                    cut = WALL_TIME_SHARE * excess
                # A short length at the rep's other end means Polar slid the
                # whole window rather than adding wall time: the 200 on 2026-12-06
                # read 28.0 ... 20.0 and he swam it in Polar's time less 1.6 s.
                other = _rep_end(rep, i, at_start)
                if other is not None and clean[other] and stroke[other] == stroke[i]:
                    expect = base if at_start else base - PUSH_OFF_S
                    cut -= max(expect - dur[other], 0.0)
                if excess < WALL_MIN_EXCESS_S or cut < WALL_MIN_EXCESS_S:
                    continue
            elif at_start and stroke[i] == "freestyle" and dur[i] > FIRST_LENGTH_ESTIMATE_S:
                cut = FIRST_LENGTH_ESTIMATE_S
            else:
                continue
            cuts[ix[i]] = cut
            target = ix[i] if at_start else (ix[i + 1] if i + 1 < len(g) else None)
            if target is not None:
                rest_add[target] = rest_add.get(target, 0.0) + cut
    if not cuts:
        return df
    hit = pd.Index(list(cuts))
    cut = pd.Series(cuts, dtype=float)
    df.loc[hit, "duration_s"] -= cut
    factor = df.loc[hit, "length_factor"] if "length_factor" in df.columns else 1.0
    # pace_s is per real reference length, so a repaired record shares the shift.
    df.loc[hit, "pace_s"] -= cut * analyze.REFERENCE_LENGTH_M / df.loc[hit, "pool_m"] / factor
    if "rest_before_s" in df.columns and rest_add:
        add = pd.Series(rest_add, dtype=float)
        df.loc[add.index, "rest_before_s"] += add
    df.loc[hit, "wall_time_estimated"] = True
    return df


def _rep_end(rep: np.ndarray, i: int, at_start: bool) -> int | None:
    """Position of the other end of the rep holding position `i`, or None for a
    one-length rep."""
    same = np.flatnonzero(rep == rep[i])
    j = int(same[-1] if at_start else same[0])
    return None if j == i else j


def _shift(df: pd.DataFrame, i, secs: float, at_start: bool | None) -> None:
    """Take `secs` out of record `i` and put it in the rest before or after it
    (`at_start`), or nowhere (None: the caller moves it)."""
    if secs <= 0:
        return
    df.loc[i, "duration_s"] -= secs
    factor = float(df.loc[i, "length_factor"]) if "length_factor" in df.columns else 1.0
    df.loc[i, "pace_s"] -= secs * analyze.REFERENCE_LENGTH_M / float(df.loc[i, "pool_m"]) / factor
    if at_start is None:
        return
    if at_start:
        df.loc[i, "start_offset_s"] += secs
        if "rest_before_s" in df.columns:
            df.loc[i, "rest_before_s"] += secs
    else:
        nxt = df.index[(df["workout_id"] == df.loc[i, "workout_id"])
                       & (df["idx"] == df.loc[i, "idx"] + 1)]
        if len(nxt) and "rest_before_s" in df.columns:
            df.loc[nxt[0], "rest_before_s"] += secs


def _apply_plan_times(df: pd.DataFrame) -> pd.DataFrame:
    """What the plan says about time, before anything is estimated.

    A break Polar folded between two planned swims was measured in `plan.read`
    and goes back into rest whole. A swim the swimmer timed himself is scaled to
    his time, every length alike: where Polar's walls landed is exactly what is
    in doubt, so no one length is singled out. Both mark their lengths so the
    wall-time estimate leaves them alone.
    """
    df["plan_timed"] = False
    if "rest_folded_s" in df.columns:
        for i in df.index[df["rest_folded_s"].fillna(0) > 0]:
            _shift(df, i, float(df.loc[i, "rest_folded_s"]), bool(df.loc[i, "folded_at_start"]))
            df.loc[i, "plan_timed"] = True
            df.loc[i, "wall_time_estimated"] = True
    if "hand_time_s" in df.columns and df["hand_time_s"].notna().any():
        timed = df[df["hand_time_s"].notna()]
        for _, g in timed.groupby(["workout_id", "rep_id"]):
            g = g.sort_values("idx")
            total = float(g["duration_s"].sum())
            want = float(g["hand_time_s"].iloc[0])
            if not 0 < want < total:
                continue
            scale = want / total
            # Every length gives up its share; the rest after the swim gets it all.
            for i in g.index[:-1]:
                _shift(df, i, float(df.loc[i, "duration_s"]) * (1 - scale), None)
            _shift(df, g.index[-1], total - want - float(
                (g["duration_s"].iloc[:-1] * (1 - scale)).sum()), False)
            df.loc[g.index, "plan_timed"] = True
            df.loc[g.index, "wall_time_estimated"] = True
    return df


# Accelerators written `Evens: 25 Fly, 25 Free, 25 Back / Odds: 25 Free, 25
# Breast, 25 Free` are one set to the swimmer, and six one-rep rows to a table
# that splits wherever the pattern changes. Single-rep runs of one distance
# that alternate between two mixed patterns are put back together.
_ALT_MIN_REPS = 4
_SHORT = {"free": "fr", "breast": "br", "back": "bk", "fly": "fl"}


def _alternating(runs: list[list[dict]]) -> list[list[dict]]:
    flat = [r[0] for r in runs]
    pats = [d["pattern"] for d in flat]
    if (len(runs) >= _ALT_MIN_REPS and all(len(r) == 1 for r in runs)
            and len({d["yards"] for d in flat}) == 1
            and None not in pats and pats[0] != pats[1]
            and all(p == pats[i % 2] for i, p in enumerate(pats))):
        return [flat]
    return runs


def _alternation_name(run: list[dict]) -> str:
    """`fr/br/fr ⇄ fl/fr/bk`: both patterns, short enough for one cell."""
    def short(p):
        return "/".join(_SHORT.get(x, x) for x in p.split("/"))
    return f"{short(run[0]['pattern'])} ⇄ {short(run[1]['pattern'])}"


def sets_for_workout(df: pd.DataFrame, repairs: set[tuple[int, int]] | None = None,
                     ref=None) -> list[dict]:
    """Collapse one workout's lengths into rows of equal distance AND stroke.

    A set is a run of equal-distance reps, which is not the same as a run of one
    stroke: four 50s freestyle then three breaststroke is one set by that
    definition. Reporting it as a single `7×50 freestyle` row is how a correction
    to those last three could be saved, applied, and still appear to have done
    nothing — the row it changed was averaging it away.

    So a set is split wherever the stroke changes, into `4×50 free` and
    `3×50 brst`. Rows keep their original `set_id` and carry a `part` index, so
    the corrections editor can still group them back into the set they came from.

    A rep's distance counts the lengths it REALLY covers, via `length_factor`, not
    the number of records the sensor wrote for it. The two differ on the 50 reps
    in this history where a missed wall fused two lengths into one record, and the
    difference was not cosmetic: `metrics` files those reps at their true distance
    while this function filed them one length short, so a repaired 50 was ranked
    against the swimmer's 25s and could never match its own personal best.

    Which means a row splits on distance as well as on stroke. `assign_sets`
    groups reps by RECORD count, so a repaired rep lands in a set beside reps that
    are genuinely shorter, and summarising the two together has no honest answer:
    the median of a 100 and a 125 is `2×112`, a distance nobody swam. Splitting
    gives `1×100` and `1×125`, each ranked against its own real distance.
    """
    repairs = repairs or set()
    out = []
    pool_yd = 25
    if "pool_m" in df.columns and df["pool_m"].notna().any():
        pool_yd = int(round(float(df["pool_m"].iloc[0]) / 0.9144))
    if "length_factor" not in df.columns:
        df = df.assign(length_factor=1.0)

    for sid, g in df.groupby("set_id"):
        reps = list(g.groupby("rep_id"))
        detail = [{
            "rep_id": int(rid),
            "seconds": float(r["duration_s"].sum()),
            "lengths": int(len(r)),
            "yards": (int(r["plan_yards"].iloc[0])
                      if "plan_yards" in r.columns and r["plan_yards"].notna().all()
                      else int(round(float(r["length_factor"].sum()) * pool_yd))),
            # A medley interval is one of each stroke, so its mode is a four-way
            # tie that pandas breaks alphabetically into 'backstroke'. Same trap
            # as the set label, one level down.
            "stroke": ("IM" if ("im_continuous" in r.columns
                                and r["im_continuous"].all())
                       else (r["predicted"].mode().iloc[0]
                             if len(r["predicted"].mode()) else "undetermined")),
            # What to CALL the rep, which is not always its ranking stroke: a 150
            # of back/breast/free is named `IM no fly` and ranked as nothing,
            # because it is not an event.
            "pattern": (str(r["pattern"].iloc[0])
                        if "pattern" in r.columns and r["pattern"].notna().all()
                        and r["pattern"].nunique() == 1 else None),
            "rest_before_s": float(r["rest_before_s"].iloc[0])
                             if "rest_before_s" in r.columns else 0.0,
        } for rid, r in reps]

        # Consecutive intervals of the same stroke AND distance become one row.
        runs: list[list[dict]] = []
        for d in detail:
            if runs and all(runs[-1][0][k] == d[k]
                            for k in ("stroke", "yards", "pattern")):
                runs[-1].append(d)
            else:
                runs.append([d])

        warmup = "warmup" in g.columns and bool(g["warmup"].all())
        parity = ("parity" in g.columns and g["parity"].notna().all()
                  and g["parity"].nunique() == 2)
        if warmup:
            runs = [detail]
        elif parity:
            # An odd/even set on a send-off (see `sendoff`): the swimmer wrote
            # it as one line, and its two halves are two swims — the free 50s
            # rank as free 50s, the IM 50s as nothing.
            half = g.groupby("rep_id")["parity"].first()
            runs = [[d for d in detail if half[d["rep_id"]] == p] for p in (0.0, 1.0)]
        else:
            runs = _alternating(runs)

        for part, run in enumerate(runs, start=1):
            rep_ids = [d["rep_id"] for d in run]
            sub = g[g["rep_id"].isin(rep_ids)]
            sub_reps = sub.groupby("rep_id")
            n_reps = len(run)
            rep_yards = run[0]["yards"]          # every rep in a run now shares it
            rep_seconds = float(sub_reps["duration_s"].sum().median())
            hidden = (bool(sub["rest_hidden"].any())
                      if "rest_hidden" in sub.columns else False)
            if parity and hidden:
                # Reps whose time is swim alone speak for the row; only when
                # every rep carries a rest is the row's pace not a pace.
                clean = sub_reps.filter(lambda r: not r["rest_hidden"].any())
                if len(clean):
                    rep_seconds = float(clean.groupby("rep_id")["duration_s"].sum().median())
                    hidden = False
            if warmup:
                n_reps, rep_yards = 1, sum(d["yards"] for d in run)
                rep_seconds = float(sub["duration_s"].sum())
            elif len({d["pattern"] for d in run}) > 1:
                run[0] = {**run[0], "pattern": _alternation_name(run)}
            note = "repaired" if repairs and any((r.workout_id, r.idx) in repairs
                                                 for r in sub.itertuples()) else ""
            row = {
                "set_id": int(sid),
                "part": part,
                "parts": len(runs),
                "reps": n_reps,
                "rep_yards": rep_yards,
                "rep_seconds": rep_seconds,
                "n": int(len(sub)),
                "stroke": run[0]["stroke"],
                "pattern": run[0]["pattern"],
                # Support work carries two extra facts, because "kick" on its own
                # invites the question. `effort` is how hard it was against this
                # swimmer's own kick sets, and `pace_ratio` is the evidence for
                # calling it kick rather than drill in the first place — the
                # boundary between them is a judgment, so the number it was
                # judged on is shown rather than hidden.
                "effort": (str(sub["effort"].mode().iloc[0])
                           if "effort" in sub.columns
                           and sub["effort"].notna().any() else None),
                "pace_ratio": (round(float(sub["set_pace_ratio"].iloc[0]), 2)
                               if "set_pace_ratio" in sub.columns
                               and pd.notna(sub["set_pace_ratio"].iloc[0]) else None),
                "confidence": float(sub["confidence"].mean()),
                "pace_s": float(sub["pace_s"].median()),
                # Per 50 for display: a 50 is the unit swimmers actually quote,
                # and it makes a 100 set comparable with a 50 set at a glance.
                "pace_50_s": rep_seconds / max(1e-9, rep_yards / 50.0),
                "hr_cost": (float(sub["hr_cost"].mean())
                            if sub["hr_cost"].notna().any() else 0.0),
                # Optional: a caller may hand us a frame assembled without the set
                # features, and a missing rest reads better as zero than a crash.
                "rest_before_s": (float(sub["rest_before_s"].iloc[0])
                                  if "rest_before_s" in sub.columns else 0.0),
                "note": note,
                "reps_detail": run,
                # Kept so a caller can tell a split row from a whole set without
                # comparing counts.
                "split_from_set": len(runs) > 1,
                # Its time includes rest Polar did not log, so the pace is not a
                # pace: shown, flagged, never ranked. See `plan.PlanReading`.
                "rest_hidden": hidden,
            }
            if warmup:
                row.update(stroke="other", pattern="warm-up", confidence=1.0)
            if ref is not None:
                row["hr_zone"] = ref.hr_zone(_absolute_hr(sub))
                # Ranked on what Polar recorded: an estimate of wall time must
                # not be able to hand out a personal best.
                recorded = ("duration_observed_s" if "duration_observed_s" in sub.columns
                            else "duration_s")
                fastest = float(sub_reps[recorded].sum().min())
                rank_seconds = rep_seconds + float(
                    (sub[recorded] - sub["duration_s"]).sum()) / max(n_reps, 1)
                # Drill, kick and unidentified lengths get no speed percentile.
                # They were ranked against other drill and kick, which reads as a
                # speed score and is not one: a 68 s "50" of kick came back at the
                # 80th percentile, and the swimmer reasonably read that as having
                # swum a fast 50. There is no swimming speed to report for a set
                # that was not swum as a stroke.
                # More than one stroke in the rep, which is what disqualifies
                # it from a single-stroke ranking — not merely the presence of a
                # pattern name, since a 50 fly identified by its block is still a
                # 50 fly and still belongs in the 50 fly field.
                partial = (bool(sub["mixed_rep"].any())
                           if "mixed_rep" in sub.columns else False) \
                    and row["stroke"] != "IM"
                if row["rest_hidden"] or warmup:
                    row["speed"] = None
                elif row["stroke"] in analyze.UNNAMED_STROKES or partial:
                    row["speed"] = None
                elif row["stroke"] == "IM":
                    row["speed"] = ref.im_percentile(rep_yards, rank_seconds)
                else:
                    row["speed"] = ref.speed_percentile(rep_yards, rank_seconds,
                                                        row["stroke"])
                # Drill and kick are not ranked, so they are never a best either
                # (he asked 11/23: the card starred drill rows and a fin kick).
                row["pr"] = (False if partial or row["rest_hidden"] or warmup
                             or row["stroke"] in analyze.UNNAMED_STROKES else
                             ref.check_pr(rep_yards, row["stroke"], fastest,
                                          int(sub["workout_id"].iloc[0])))
                row["best_rep_s"] = fastest
            out.append(row)
    return out


# Pace is quoted per 100 yards because that is the unit Polar's own summary uses,
# and a figure meant to be checked against the watch has to be in the watch's
# unit. Per-50 stays on the set rows, where a swimmer reads intervals.
PACE_YARDS = 100.0


def pace_summary(df: pd.DataFrame, header: dict | None = None) -> dict:
    """Time and pace as the watch reports them, then as the swim actually went.

    Polar's own summary gives two durations — 1:31:01 elapsed over 50:15 swum —
    and quotes pace against the second, not the first. The card and the dashboard
    carried only the first, so an hour and a half of pool time read as the swim
    and no pace appeared anywhere. Both figures are recoverable exactly: swim time
    is the sum of the length records (the sensor only times a length while it is
    being swum), and average pace is that over the distance. On the 2026-09-04
    swim this reproduces Polar's 50:15 and 1:56 /100 yd to the second.

    Three views, in widening honesty:

      total       every length, matching the watch
      by_stroke   one row per inferred stroke, so a breaststroke set is not
                  averaged into a freestyle number
      confident   only the lengths the classifier could name a stroke for. Drill,
                  kick and everything it could not identify are dropped, which is
                  the whole point: a set of single-arm drill is slow because it is
                  drill, and leaving it in the average makes a good swim look bad.

    The headline pace is quoted against the distance the WATCH reported, so it
    reconciles with Polar to the second and can be checked against it. Where a
    missed turn was repaired the real distance is longer — a fused record covers
    two lengths — and that figure is carried separately as `repaired_pace_100_s`
    rather than silently replacing the one on the watch. Polar's distance is data
    and the repair is inference; the two are never conflated. The per-stroke rows
    have no choice but to use the repaired distance, since the watch does not
    break its total down by stroke.
    """
    header = header or {}
    if df is None or df.empty:
        return {}

    # The artifact floor belongs to the swimmer, not to one practice. `card_extras`
    # puts it on the header because it holds the reference; a caller without one
    # falls back to this frame, which is right when the frame IS the history.
    median_pace_s = float(header.get("median_pace_s") or df["pace_s"].median())

    d = df.copy()
    if "length_factor" not in d.columns:
        d["length_factor"] = 1.0
    d["yards"] = d["length_factor"] * d["pool_m"] / 0.9144

    swim_s = float(d["duration_s"].sum())
    total_yd = float(d["yards"].sum())
    elapsed_s = float(header.get("duration_s") or swim_s)
    reported_yd = round((header.get("distance_m") or 0) / 0.9144) or round(total_yd)

    def block(g: pd.DataFrame) -> dict:
        seconds = float(g["duration_s"].sum())
        yards = float(g["yards"].sum())
        return {
            "lengths": int(len(g)),
            "yards": int(round(yards)),
            "seconds": round(seconds, 1),
            "pace_100_s": round(seconds / (yards / PACE_YARDS), 1) if yards else None,
        }

    by_stroke = []
    for stroke, g in d.groupby("predicted"):
        row = block(g)
        row["stroke"] = str(stroke)
        # Left unrounded: the dashboard draws these as pie arcs, and six shares
        # each rounded to a tenth do not add up to a circle. Display rounds them.
        row["pct"] = 100 * row["yards"] / total_yd if total_yd else 0.0
        row["confidence"] = round(float(g["confidence"].mean()), 2)
        row["named"] = str(stroke) in analyze.NAMED_STROKES
        by_stroke.append(row)
    # Fastest first: the question these rows answer is "how quick is each stroke",
    # and ordering by share instead buries a sprint stroke under the warm-up.
    by_stroke.sort(key=lambda r: (r["pace_100_s"] is None, r["pace_100_s"]))

    named = d[d["predicted"].isin(analyze.NAMED_STROKES)]
    confident = None
    if len(named):
        confident = block(named)
        confident["pct_of_yards"] = (round(100 * confident["yards"] / total_yd, 1)
                                     if total_yd else 0.0)
        confident["strokes"] = sorted(named["predicted"].unique().tolist())
        confident["best_100_s"] = _best_length_pace(named, median_pace_s)

    repaired_pace = (round(swim_s / (total_yd / PACE_YARDS), 1)
                     if total_yd else None)
    reported_pace = (round(swim_s / (reported_yd / PACE_YARDS), 1)
                     if reported_yd else repaired_pace)
    return {
        "elapsed_s": round(elapsed_s, 1),
        "swim_time_s": round(swim_s, 1),
        "rest_s": round(max(0.0, elapsed_s - swim_s), 1),
        "rest_pct": round(100 * max(0.0, elapsed_s - swim_s) / elapsed_s, 1)
                    if elapsed_s else 0.0,
        "yards": int(round(total_yd)),
        "reported_yards": int(reported_yd),
        "avg_pace_100_s": reported_pace,
        # Only worth showing when a repair actually moved the distance; equal
        # values would read as two different measurements of the same thing.
        "repaired_pace_100_s": (repaired_pace
                                if int(round(total_yd)) != int(reported_yd)
                                else None),
        "by_stroke": by_stroke,
        "confident": confident,
    }


def _best_length_pace(named: pd.DataFrame, median_pace_s: float) -> float | None:
    """The fastest length, per 100 yd, with sensor artifacts excluded.

    The pace is already repaired, but only where a split was actually detected —
    a spurious wall needs a matching PAIR to be recognised, and an unmatched one
    survives as a single impossibly fast record. Reporting it as a best is the
    exact failure `metrics.PLAUSIBLE_FLOOR_RATIO` exists to prevent: across this
    history it produced a 0:34 /100 yd "best length", which is 8.5 s for 25 yd.
    Matching what the watch reports is not worth quoting a time nobody swam, and
    Polar does not filter these.

    The floor is a fraction of the swimmer's whole-history median, not of the one
    workout's. A drill-heavy session has a slow median, and taking 65% of THAT
    threw out a genuine 16.8 s sprint from the same practice.
    """
    from .metrics import PLAUSIBLE_FLOOR_RATIO

    pace = named["pace_recorded_s"] if "pace_recorded_s" in named.columns else named["pace_s"]
    plausible = pace[pace >= median_pace_s * PLAUSIBLE_FLOOR_RATIO]
    if plausible.empty:
        return None
    return round(float(plausible.min()) * PACE_YARDS / 25.0, 1)


def _absolute_hr(g: pd.DataFrame) -> float:
    """Mean heart rate over a set, in bpm.

    `hr_cost` is relative to the workout's own baseline, which is right for
    comparing effort within a session but wrong for zoning — a zone is defined
    against absolute maximum heart rate.
    """
    if "hr_abs" in g.columns and g["hr_abs"].notna().any():
        return float(g["hr_abs"].mean())
    return float("nan")


def season_summary(engine: Engine, start: dt.date | None = None,
                   end: dt.date | None = None) -> dict:
    """Totals, stroke mix, and a month-by-month trend over a date range."""
    heads = workout_headers(engine, start, end)
    if heads.empty:
        return {"workouts": 0}

    lengths_df = classified_lengths(engine)
    lengths_df = lengths_df[lengths_df["workout_id"].isin(heads["id"])]

    heads = heads.assign(month=pd.to_datetime(heads["start_time"]).dt.to_period("M"))
    monthly = heads.groupby("month").agg(
        swims=("id", "count"),
        yards=("distance_m", lambda s: round(s.sum() / 0.9144)),
        avg_hr=("avg_hr", "mean"),
    ).reset_index()
    # Periods are convenient to group by but are not JSON-serializable, and this
    # result is returned over HTTP as well as printed.
    monthly["month"] = monthly["month"].astype(str)

    mix = (lengths_df["predicted"].value_counts(normalize=True) * 100).round(1)
    pace_trend = (lengths_df.assign(
        month=lengths_df["workout_id"].map(
            heads.set_index("id")["month"].to_dict()))
        .groupby("month")["pace_s"].median().round(1))

    return {
        "workouts": int(len(heads)),
        "yards": int(round(heads["distance_m"].sum() / 0.9144)),
        "hours": round(float(heads["duration_s"].sum()) / 3600, 1),
        "lengths": int(len(lengths_df)),
        "first": str(heads["start_time"].min())[:10],
        "last": str(heads["start_time"].max())[:10],
        "stroke_mix_pct": mix.to_dict(),
        "monthly": [{k: (None if pd.isna(v) else v) for k, v in row.items()}
                    for row in monthly.to_dict("records")],
        "median_pace_by_month": {str(k): v for k, v in pace_trend.items()},
    }


def overall_summary(engine: Engine, ref) -> dict:
    """Everything for the summary tab: totals, heart rate, load, and mix."""
    import numpy as np
    from .models import hr_samples as hr_t

    heads = workout_headers(engine)
    lengths_df = classified_lengths(engine)
    if heads.empty:
        return {"workouts": 0}

    with engine.connect() as c:
        hr = np.array([r[0] for r in c.execute(sa.select(hr_t.c.hr))], dtype=float)

    # Time in each zone across the whole database, at one sample per second.
    zone_time = []
    bounds = ref.zone_bounds()
    for i, band in enumerate(bounds):
        lo, hi = band["low"], band["high"]
        # Zones start at resting heart rate, so anything below it belongs to the
        # bottom band rather than to no band at all — otherwise the breakdown
        # quietly loses the warm-up and stops summing to 100%.
        if i == 0:
            lo = 0
        if i == len(bounds) - 1:
            hi = max(hi, int(hr.max()) + 1) if len(hr) else hi
        seconds = int(((hr >= lo) & (hr < hi)).sum()) if len(hr) else 0
        zone_time.append({**band, "seconds": seconds,
                          "pct": round(100 * seconds / max(1, len(hr)), 1)})

    efforts = [ref.effort_score(int(w)) for w in heads["id"]]
    efforts = [e["trimp"] for e in efforts if e]

    mix = (lengths_df["predicted"].value_counts(normalize=True) * 100).round(1)
    dates = pd.to_datetime(heads["start_time"])

    # The same question the workout page answers, asked of the whole history: how
    # much of all those hours was swimming, and how fast was each stroke. `hours`
    # below is pool time and always was — it counts every minute spent on a wall.
    pace = pace_summary(lengths_df, {
        "duration_s": float(heads["duration_s"].sum()),
        "distance_m": float(heads["distance_m"].sum()),
        "median_pace_s": ref.median_pace_s,
    })

    return {
        "workouts": int(len(heads)),
        "yards": int(round(heads["distance_m"].sum() / 0.9144)),
        "hours": round(float(heads["duration_s"].sum()) / 3600, 1),
        "swim_hours": round(pace["swim_time_s"] / 3600, 1) if pace else None,
        "pace": pace,
        "lengths": int(len(lengths_df)),
        "first": str(heads["start_time"].min())[:10],
        "last": str(heads["start_time"].max())[:10],
        "weeks": max(1, int((dates.max() - dates.min()).days / 7)),
        "hr_max": int(ref.hr_max),
        "hr_mean": int(np.nanmean(hr)) if len(hr) else 0,
        "hr_p95": int(np.percentile(hr, 95)) if len(hr) else 0,
        "hr_samples": int(len(hr)),
        "zone_time": zone_time,
        "total_trimp": round(sum(efforts), 1),
        "mean_trimp": round(sum(efforts) / max(1, len(efforts)), 1),
        "stroke_mix_pct": mix.to_dict(),
        "longest_yards": int(round(heads["distance_m"].max() / 0.9144)),
        "implausible_reps": int(getattr(ref, "implausible_reps", 0)),
    }


def personal_bests(engine: Engine, ref) -> list[dict]:
    """Every best the history supports, single-stroke and medley alike.

    Each row carries whether its distance is one the stroke is actually raced at,
    so the UI can lead with the events that mean something without throwing away
    the rest — a fastest 75 is still this swimmer's fastest 75.
    """
    from . import metrics

    out = []
    for (yards, stroke), best in ref.best_rep.items():
        out.append({
            "yards": int(yards),
            "stroke": stroke,
            "seconds": round(best["seconds"], 1),
            "pace_per_50": round(best["seconds"] / (yards / 50.0), 1),
            "date": best["date"],
            "workout_id": int(best["workout_id"]),
            "n_attempts": int(len(ref.rep_times_by_distance_stroke.get(
                (int(yards), stroke), []))),
            "competitive": metrics.is_competitive(yards, stroke),
            "form": None,
            "splits_s": None,
        })

    for yards, best in getattr(ref, "best_im", {}).items():
        out.append({
            "yards": int(yards),
            "stroke": "IM",
            "seconds": round(best["seconds"], 1),
            "pace_per_50": round(best["seconds"] / (yards / 50.0), 1),
            "date": best["date"],
            "workout_id": int(best["workout_id"]),
            "n_attempts": int(best["n_rounds"]),
            "competitive": metrics.is_competitive(yards, "IM"),
            # A broken medley off four walls is quicker than one swum straight,
            # so the two are labelled rather than silently compared.
            "form": "continuous" if best["continuous"] else "broken",
            "splits_s": best["splits_s"],
        })

    out.sort(key=lambda r: (r["stroke"], r["yards"]))
    return out


def card_extras(engine, workout_id: int, df, ref=None) -> dict:
    """Effort, per-workout time in zone, and any personal bests, for the card.

    Shared by the CLI and the web UI so the pasted card and the one shown on
    screen are the same card — they had drifted, and the dashboard was rendering
    a dash in every zone and speed column because it built the rows without a
    reference attached.
    """
    import numpy as np
    from . import analyze, metrics, render
    from .models import hr_samples

    # The web UI already holds a reference and rebuilding it here would rescan
    # every length in the database to render one card.
    if ref is None:
        ref = metrics.build_reference(engine, classified_lengths(engine))
    trim = (excluded_trim(engine, workout_id) or {}).get("lead_s", 0.0)
    with engine.connect() as c:
        hr = np.array([r[0] for r in c.execute(
            sa.select(hr_samples.c.hr)
            .where(sa.and_(hr_samples.c.workout_id == workout_id,
                           hr_samples.c.t_s >= trim))
            .order_by(hr_samples.c.t_s))], dtype=float)

    zone_time = []
    for band in ref.zone_bounds():
        seconds = int(((hr >= band["low"]) & (hr < band["high"])).sum()) if len(hr) else 0
        if seconds:
            zone_time.append({**band, "seconds": seconds,
                              "pct": round(100 * seconds / max(1, len(hr)), 1)})

    res = analyze.analyze(engine, workout_id=workout_id, persist=False)
    sets = sets_for_workout(
        df, {(r.workout_id, r.idx) for r in res.repairs}, ref)
    prs = [f"{s['reps']}×{s['rep_yards']} {s['stroke']} "
           f"{render._fmt_rep(s['rep_seconds'])}"
           for s in sets if s.get("pr")]

    return {"effort": ref.effort_score(workout_id), "zone_time": zone_time,
            "prs": prs,
            # So `pace_summary` can screen sensor artifacts against the swimmer's
            # own history rather than against this one workout.
            "median_pace_s": ref.median_pace_s}

def format_season(summary: dict) -> str:
    """Terminal-friendly rendering of `season_summary`."""
    if not summary.get("workouts"):
        return "no workouts in range"
    L = [
        f"  {summary['workouts']} swims   {summary['yards']:,} yd   "
        f"{summary['hours']} h   {summary['lengths']:,} lengths",
        f"  {summary['first']} .. {summary['last']}",
        "",
        "  stroke mix (inferred)",
    ]
    for k, v in sorted(summary["stroke_mix_pct"].items(), key=lambda kv: -kv[1]):
        L.append(f"    {k:<14} {v:>5.1f}%  {'▇' * int(v / 2)}")
    L += ["", "  by month"]
    for row in summary["monthly"]:
        month = str(row["month"])
        pace = summary["median_pace_by_month"].get(month, "-")
        hr = f"{row['avg_hr']:.0f}" if row.get("avg_hr") is not None else "-"
        L.append(f"    {month}  {row['swims']:>2} swims  {row['yards']:>6,} yd  "
                 f"med {pace}s/25  avg HR {hr}")
    return "\n".join(L)
