"""Recognise medley-order stroke patterns inside a single rep.

`analyze.detect_im` can only see a medley that REPEATS: it needs two or more
identical four-part rounds before it will claim anything. That covers `4x100 IM`
and misses everything else a swimmer actually writes down — a lone 200 IM, a
150 with the free dropped, an IM ladder where every rep is a different length.
On the 2026-09-11 practice the last five reps were

    50 fly · 100 fly/back · 150 fly/back/breast · 200 IM · 150 back/breast/free

and the repeating-round detector saw none of it, because no two reps had the same
shape. The pace/cost classifier then called the 200 IM "butterfly" and the two
150s "backstroke" and "freestyle".

The structure those five reps share is not repetition. It is that each one is a
**contiguous window of the medley order** — fly, back, breast, free — swum at one
distance per stroke. Drop the front and you get `back/breast/free`; drop the back
and you get `fly/back/breast`; take the whole thing and you get an IM; run it
backwards and you get a reverse IM. That is a small, closed grammar, and it is
worth recognising because within it the ORDER does the work that pace cannot:

    This swimmer's backstroke and breaststroke sit at 1.35 and 1.35 times
    freestyle pace — the same number. No threshold on time will ever tell them
    apart. But backstroke always comes BEFORE breaststroke in a medley, so
    inside a recognised pattern their positions name them and no discrimination
    by speed is needed at all.

So the method is:

  1. **Profile.** Learn what each stroke costs this swimmer, as a multiple of
     their freestyle pace, from reps that are unambiguously full medleys.
  2. **Anchor locally.** Day-to-day pace varies enormously here (a 100 IM at
     24 s/length in March, 60 s/length in April), so where a workout contains a
     full IM its own legs become that day's profile. The history-wide ratios are
     the fallback, and they carry lower confidence because they are looser.
  3. **Match.** Score every window of the grammar against the rep's leg times,
     and require the winner to beat both the runner-up AND the "it was all one
     stroke" hypothesis by a clear margin. Anything short of that is left alone
     for the ordinary classifier — a pattern claimed wrongly is worse than no
     pattern, because it renames four lengths at high confidence.

What this deliberately does NOT do is guess at the two-leg patterns whose strokes
are indistinguishable for the swimmer in question. With backstroke and
breaststroke at the same pace, a 100 of `fly/back` and a 100 of `back/breast`
have the same signature, and the margin rule rejects both rather than picking
one. A local anchor, which measures the two separately on the day, is usually
what rescues those.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .analyze import IM_ORDER, REFERENCE_LENGTH_M

# A leg is one stroke's share of the rep, and it is swum at a distance a swimmer
# would write down. Allowing arbitrary leg lengths is what lets a 150 be read as
# two 75s — a shape nobody swims — so the legal leg distances are named instead.
LEG_YARDS = (25.0, 50.0, 100.0)
LEG_TOLERANCE_YD = 2.0

MIN_LEGS = 2               # one leg is not a pattern, it is just a rep
MAX_LEGS = 4               # the medley has four strokes
# ...but a rep read ON ITS OWN needs three. A two-leg rep offers two numbers, and
# there are six two-leg windows to spread over them, so one of them fits almost
# any pair: a 50 that went 31.2 then 24.8 is a perfect `back/fly` against this
# swimmer's profile and is far more likely a descending 50 free. Requiring three
# legs to seed a match cut this history from 273 claims to a defensible core,
# almost all of the loss being exactly those two-leg coincidences. Two-leg reps
# are still labelled — but only from inside a block, where the reps around them
# supply the evidence the rep itself lacks.
SEED_MIN_LEGS = 3

# How well the winning window has to fit, as mean relative error against the
# profile. At 0.10 a 30 s leg may sit 3 s off its prediction, which is about the
# spread a real leg shows; loosening it to 0.15 starts admitting fading
# freestyle reps as reverse medleys.
MAX_ERROR = 0.10
# ...and how much better it has to fit than its two rivals. `UNIFORM_MARGIN`
# guards against the commonest false positive by far — a descending freestyle
# swim, whose legs genuinely do get faster — by insisting the pattern explain the
# rep far better than a single stroke does. `RIVAL_MARGIN` is what makes the
# detector decline to choose between two windows that fit equally well.
UNIFORM_MARGIN = 1.8
RIVAL_MARGIN = 1.4
# Reverse medleys are real but rare: 9 of this swimmer's 85 candidate medleys ran
# backwards, against 76 forwards. A rep that starts fast and finishes slow is far
# more often a swimmer fading than a reverse IM, so the backwards windows are
# scored with a handicap and win only when they fit clearly better.
REVERSE_PENALTY = 1.15

# Names a swimmer would use. Everything else is spelled out leg by leg.
_ABBREV = {"butterfly": "fly", "backstroke": "back",
           "breaststroke": "breast", "freestyle": "free"}
_NAMED = {
    IM_ORDER: "IM",
    IM_ORDER[::-1]: "reverse IM",
    IM_ORDER[:3]: "IM no free",
    IM_ORDER[1:]: "IM no fly",
    IM_ORDER[:3][::-1]: "reverse IM no free",
    IM_ORDER[1:][::-1]: "reverse IM no fly",
}


def pattern_name(legs: tuple[str, ...]) -> str:
    """What a swimmer would call this window of the medley order."""
    if legs in _NAMED:
        return _NAMED[legs]
    return "/".join(_ABBREV[s] for s in legs)


def windows(k: int) -> list[tuple[tuple[str, ...], bool]]:
    """Every contiguous run of `k` strokes in medley order, each way round.

    Returned with a flag saying whether the run is backwards, because the
    backwards ones are scored against a prior and the caller needs to know which
    is which.
    """
    if not MIN_LEGS <= k <= MAX_LEGS:
        return []
    out = [(IM_ORDER[i:i + k], False) for i in range(len(IM_ORDER) - k + 1)]
    out += [(legs[::-1], True) for legs, _ in out]
    return out


@dataclass
class Profile:
    """Seconds per reference length for each stroke, and where it came from.

    `source` is not decoration. A profile measured from a full IM in the same
    workout is a measurement of this swimmer on this day; one derived from
    history-wide ratios is an estimate that ignores how the day is going. Both
    are usable and they are not equally good, so the difference is carried
    through to the confidence of everything matched against them.
    """
    pace: dict[str, float]
    source: str                     # 'workout' | 'history'
    free_pace_s: float = 0.0

    def usable(self) -> bool:
        return len(self.pace) == len(IM_ORDER) and all(v > 0 for v in self.pace.values())


@dataclass
class PatternMatch:
    """One rep read as a window of the medley order."""
    workout_id: int
    rep_id: int
    set_id: int
    legs: tuple[str, ...]
    leg_lengths: int                # pool lengths per leg
    leg_pace_s: list[float]         # observed, per reference length
    idxs: list[int]
    score: float                    # mean relative error against the profile
    margin: float                   # runner-up error / winner error
    confidence: float
    source: str
    block: int = 0                  # consecutive matched reps share a block number
    part: int = 0                   # which rung, where one rep held two; else 0
    # The stroke of every record, where the legs are not all one length — a 125
    # IM swims one stroke for 50. None when `leg_lengths` divides the rep evenly.
    per_length: tuple[str, ...] | None = None

    @property
    def name(self) -> str:
        return pattern_name(self.legs)

    @property
    def reverse(self) -> bool:
        """Whether the window runs backwards through the medley order."""
        return (len(self.legs) >= MIN_LEGS
                and IM_ORDER.index(self.legs[1]) < IM_ORDER.index(self.legs[0]))

    @property
    def is_medley(self) -> bool:
        """A full four-stroke medley, either direction.

        Reported separately because a whole medley is not a rep of any one
        stroke — it must not compete for the 100 backstroke best — while a
        partial window is still three strokes' worth of ordinary swimming.
        """
        return len(self.legs) == len(IM_ORDER)

    def label_for(self, idx: int) -> str | None:
        """Which stroke covers record `idx`, or None if this rep does not."""
        if idx not in self.idxs:
            return None
        return self.stroke_at(self.idxs.index(idx))

    def stroke_at(self, pos: int) -> str:
        """The stroke of the rep's `pos`-th record."""
        if self.per_length is not None:
            return self.per_length[pos]
        return self.legs[pos // self.leg_lengths]


# --- profile ---------------------------------------------------------------
# An anchor is a rep that can only be a full medley. The test is deliberately
# not "the last leg is fastest and the legs differ" — that is also what a
# descending freestyle 300 looks like, and 27 of this swimmer's 112 reps passing
# that test were exactly that. What separates a medley is the SIZE of the gap:
# the non-free legs of a real medley run 1.1 to 1.5 times freestyle pace, while
# a descending free swim holds every leg within a few percent of it.
ANCHOR_MIN_RATIO = 1.10        # every non-free leg, against the free leg
ANCHOR_MIN_MEDIAN_RATIO = 1.20  # and the typical one, by more
# ...and against the DAY's freestyle, not only the rep's own last leg. A free
# 100 finished with a sprint (10/6: 23.2 21.6 22.4 then a real 17.6) has three
# ordinary free lengths at 1.2-1.3x its last one. Across the history real
# medleys sit at 1.2-1.4x the day's free and those reps at 0.9-1.08x; 10/6's
# "100 IM" was one, inside a 3x100 free descend.
ANCHOR_MIN_DAY_RATIO = 1.15


def find_anchors(df: pd.DataFrame) -> list[dict]:
    """Reps whose leg times can only be a full medley.

    Both directions are looked for, so a workout of reverse IMs can still
    anchor itself. Nothing here consults the classifier — the point of an anchor
    is to be evidence the classifier does not have.
    """
    out: list[dict] = []
    if df.empty:
        return out
    for (wid, rid), g in df.groupby(["workout_id", "rep_id"], sort=True):
        g = g.sort_values("idx")
        legs = _leg_pace(g, len(IM_ORDER))
        if legs is None:
            continue
        for reverse in (False, True):
            v = legs[::-1] if reverse else legs
            free, others = v[-1], v[:-1]
            if free <= 0 or others.min() < free * ANCHOR_MIN_RATIO:
                continue
            if float(np.median(others)) < free * ANCHOR_MIN_MEDIAN_RATIO:
                continue
            ref = float(g["free_ref_s"].iloc[0]) if "free_ref_s" in g.columns else np.nan
            if np.isfinite(ref) and float(np.median(others)) < ref * ANCHOR_MIN_DAY_RATIO:
                continue
            order = IM_ORDER[::-1] if reverse else IM_ORDER
            out.append(dict(workout_id=int(wid), rep_id=int(rid), reverse=reverse,
                            pace={s: float(x) for s, x in zip(order, v)}))
            break                   # a rep anchors one way or the other, not both
    return out


def learn_ratios(df: pd.DataFrame) -> dict[str, float]:
    """Each stroke's pace as a multiple of freestyle pace, over the whole history.

    Ratios rather than absolute times, because absolute times do not transfer
    between days: this swimmer's 100 IM legs range from 18 s to 60 s depending on
    the session, while the RELATIVE cost of butterfly against freestyle is a fact
    about the swimmer and holds across all of it.
    """
    anchors = find_anchors(df)
    if not anchors:
        return {}
    rows = []
    for a in anchors:
        free = a["pace"]["freestyle"]
        if free > 0:
            rows.append({s: v / free for s, v in a["pace"].items()})
    if not rows:
        return {}
    med = pd.DataFrame(rows).median()
    return {s: float(med[s]) for s in IM_ORDER}


def profile_for(g: pd.DataFrame, ratios: dict[str, float],
                anchors: list[dict]) -> Profile | None:
    """The best per-stroke pace estimate available for one workout.

    A full medley swum in this very workout beats anything learned from history,
    because it measures all four strokes under the conditions of the day. Where
    there is none, the history-wide ratios are scaled by the workout's own
    freestyle pace — which is estimated as a low percentile of its length times,
    the fastest thing in a practice being freestyle for this swimmer.
    """
    mine = [a for a in anchors if a["workout_id"] == int(g["workout_id"].iloc[0])]
    if mine:
        pace = {s: float(np.median([a["pace"][s] for a in mine])) for s in IM_ORDER}
        return Profile(pace=pace, source="workout", free_pace_s=pace["freestyle"])

    if not ratios:
        return None
    # The 15th percentile, not the minimum: the minimum in this history is
    # routinely a mis-timed record (a missed wall leaves a 15 s "length"), and
    # anchoring a whole workout's profile on a sensor defect would drag every
    # prediction fast.
    free = float(np.nanpercentile(g["pace_s"].to_numpy(dtype=float), 15))
    if not np.isfinite(free) or free <= 0:
        return None
    return Profile(pace={s: free * ratios[s] for s in IM_ORDER},
                   source="history", free_pace_s=free)


# --- matching ---------------------------------------------------------------
def _leg_pace(g: pd.DataFrame, k: int) -> np.ndarray | None:
    """Split one rep into `k` equal legs, as seconds per reference length.

    Returns None when the rep cannot be divided that way, or when the resulting
    leg is not a distance anyone swims. Normalising to the reference length is
    what lets a 25 yd pool and a 25 m pool be matched against one profile.
    """
    n = len(g)
    if k <= 0 or n % k:
        return None
    per_leg = n // k
    pool_m = float(g["pool_m"].iloc[0])
    if pool_m <= 0:
        return None
    leg_yd = per_leg * pool_m / 0.9144
    if not any(abs(leg_yd - y) <= LEG_TOLERANCE_YD for y in LEG_YARDS):
        return None
    norm = REFERENCE_LENGTH_M / pool_m
    secs = g["duration_s"].to_numpy(dtype=float)
    if not np.isfinite(secs).all():
        return None
    return secs.reshape(k, per_leg).sum(axis=1) * norm / per_leg


def _error(legs_pace: np.ndarray, strokes: tuple[str, ...],
           profile: Profile) -> float:
    """Mean relative error of one window against the profile.

    Relative, so a slow stroke is not penalised merely for being slow, and the
    same threshold works for a 25 yd leg and a 100 yd one.
    """
    pred = np.array([profile.pace[s] for s in strokes], dtype=float)
    return float(np.mean(np.abs(legs_pace - pred) / pred))


def match_rep(g: pd.DataFrame, profile: Profile) -> PatternMatch | None:
    """Read one rep as a window of the medley order, or decline to.

    Every legal division of the rep into equal legs is tried, and within each
    division the windows of the grammar compete with the four "it was all one
    stroke" hypotheses. Comparing them at the SAME division matters: a two-leg
    reading has two residuals and a four-leg reading has four, so an error
    averaged over one is not comparable with an error averaged over the other,
    and the uniform hypothesis has to be evaluated leg by leg rather than over
    the rep as a whole to be a fair rival.
    """
    if not profile.usable():
        return None
    g = g.sort_values("idx")
    best: tuple[float, float, tuple[str, ...], int, np.ndarray] | None = None

    for k in range(SEED_MIN_LEGS, MAX_LEGS + 1):
        legs_pace = _leg_pace(g, k)
        if legs_pace is None or legs_pace.min() <= 0:
            continue

        scored = []
        for strokes, reverse in windows(k):
            err = _error(legs_pace, strokes, profile)
            scored.append((err * (REVERSE_PENALTY if reverse else 1.0), strokes))
        if not scored:
            continue
        scored.sort()
        (winner_err, winner), = scored[:1]

        # The rival that matters most: one stroke, held for the whole rep. A
        # descending freestyle swim beats every medley window on this test.
        uniform = min(_error(legs_pace, (s,) * k, profile) for s in IM_ORDER)
        if uniform < winner_err * UNIFORM_MARGIN:
            continue
        runner_up = scored[1][0] if len(scored) > 1 else np.inf
        if runner_up < winner_err * RIVAL_MARGIN:
            continue                        # two windows fit; say nothing
        if winner_err > MAX_ERROR:
            continue

        margin = min(runner_up, uniform) / max(winner_err, 1e-9)
        if best is None or winner_err < best[0]:
            best = (winner_err, margin, winner, len(g) // k, legs_pace)

    if best is None:
        return None
    err, margin, strokes, per_leg, legs_pace = best
    # Fit quality first, then how far clear of the alternatives it landed, then a
    # penalty for a profile borrowed from other days rather than measured today.
    conf = 0.92 - 2.5 * err + min(0.04, 0.01 * (margin - RIVAL_MARGIN))
    if profile.source != "workout":
        conf -= 0.15
    return PatternMatch(
        workout_id=int(g["workout_id"].iloc[0]), rep_id=int(g["rep_id"].iloc[0]),
        set_id=int(g["set_id"].iloc[0]) if "set_id" in g.columns else 0,
        legs=strokes, leg_lengths=per_leg,
        leg_pace_s=[round(float(x), 2) for x in legs_pace],
        idxs=[int(i) for i in g["idx"]], score=round(err, 4),
        margin=round(float(margin), 2), confidence=round(min(0.95, max(0.35, conf)), 3),
        source=profile.source)


# --- uneven medleys --------------------------------------------------------
# A 125 IM swims one of the four strokes for 50: `50 Fly + 25 Back + 25 Br +
# 25 Fr`. Five records cannot be cut into four equal legs, so `match_rep` never
# sees it, and a pace fit could not read it anyway: this swimmer's fly, back and
# breast all run about 29 s a length, so "five lengths of one stroke" fits the
# rep nearly as well as any medley does (2026-10-22: eight 125 IMs read as
# freestyle and breaststroke).
#
# What does mark it is the finish. The free leg is the one fast stroke, and it
# comes last: a run of slow lengths and then a clearly quicker one or two. The
# test is on the GAP, not the order alone — the slowest free length must beat
# the fastest non-free one by `UNEVEN_MIN_SEP` — and the non-free lengths must
# sit well above the day's own freestyle, which is what keeps out a free 125
# with a sprint finish (its slow lengths are just ordinary free). Across the
# history this fires on four of 10/22's eight 125s and on 9/28 lengths 58-62,
# a planned 125 IM; nothing else on a plan day.
#
# Which stroke got the extra 25 is read from pace against the profile, which is
# weak, but every reading shares three of its four non-free labels with the
# truth's at worst, so a wrong guess costs one length rather than the rep.
UNEVEN_LENGTHS = 5
UNEVEN_MIN_SEP = 1.10
UNEVEN_MIN_DAY_RATIO = 1.15
UNEVEN_CONFIDENCE = 0.55


def match_uneven(g: pd.DataFrame, profile: Profile) -> PatternMatch | None:
    """Read a five-length rep as an IM with one stroke swum for two lengths."""
    if len(g) != UNEVEN_LENGTHS or not profile.usable():
        return None
    g = g.sort_values("idx")
    pool_m = float(g["pool_m"].iloc[0])
    if pool_m <= 0 or abs(pool_m / 0.9144 - 25.0) > LEG_TOLERANCE_YD:
        return None
    pace = g["duration_s"].to_numpy(dtype=float) * REFERENCE_LENGTH_M / pool_m
    if not np.isfinite(pace).all() or pace.min() <= 0:
        return None
    ref = float(g["free_ref_s"].iloc[0]) if "free_ref_s" in g.columns else np.nan

    best = None
    for n_free in (1, 2):
        slow, fast = pace[:-n_free], pace[-n_free:]
        # Rounded: lengths come in 0.8 s steps, so 26.4 / 24.0 is exactly 1.10.
        sep = round(float(slow.min() / fast.max()), 3)
        if sep < UNEVEN_MIN_SEP:
            continue
        if np.isfinite(ref) and float(np.median(slow)) < ref * UNEVEN_MIN_DAY_RATIO:
            continue
        doubled = (3,) if n_free == 2 else (0, 1, 2)
        for d in doubled:
            seq = tuple(st for i, st in enumerate(IM_ORDER)
                        for _ in range(2 if i == d else 1))
            pred = np.array([profile.pace[st] for st in seq])
            err = float(np.mean(np.abs(pace - pred) / pred))
            if best is None or (sep, -err) > (best[0], -best[1]):
                best = (sep, err, seq)
    if best is None:
        return None
    sep, err, seq = best
    return PatternMatch(
        workout_id=int(g["workout_id"].iloc[0]), rep_id=int(g["rep_id"].iloc[0]),
        set_id=int(g["set_id"].iloc[0]) if "set_id" in g.columns else 0,
        legs=IM_ORDER, leg_lengths=1,
        leg_pace_s=[round(float(x), 2) for x in pace],
        idxs=[int(i) for i in g["idx"]], score=round(err, 4),
        margin=round(float(sep), 2), confidence=UNEVEN_CONFIDENCE,
        source=profile.source, per_length=seq)


# --- blocks -----------------------------------------------------------------
# A rep read on its own is often genuinely ambiguous, and the reference practice
# shows why. Its `100 fly/back` legs came in at 29.2 and 32.0 s per length. Read
# alone, `fly/back` (27.2, 32.8) and a uniform breaststroke 100 (31.2, 31.2) fit
# about equally well, so `match_rep` correctly refuses to choose. What resolves it
# is not a better threshold but the four reps around it: a 50, a 150, a 200 IM and
# another 150, all swum at 50 yd per stroke. Fix the leg distance at 50 and each
# rep's NUMBER of legs is forced by its distance — the 50 has one, the 100 two, the
# 150 three, the 200 four — leaving only the window's starting stroke free. That is
# at most four possibilities per rep, and one shared profile has to explain every
# leg of every rep at once.
#
# Under that constraint the ambiguity disappears. `fly/back` explains the 100 in a
# block whose 200 is a measured IM; uniform breaststroke explains the block not at
# all.
BLOCK_MARGIN = 1.8         # the block must beat "every rep was one stroke" by this
# Ladders and sliding windows move the window one stroke at a time. That is a
# preference, not a rule: the cost is set far too small to override a real
# difference in fit, and only decides between readings that fit equally well.
TRANSITION_COST = 0.004
# A single-leg rep contributes one number, which is thin evidence. One is allowed
# at each END of a block — an IM ladder opens with a 50 fly and closes with a 50
# free — but never in the middle, where it would let a block grow on through a
# whole freestyle set.
EDGE_SINGLE_MAX_ERROR = 0.06


@dataclass
class Block:
    """A run of consecutive reps read together as one medley structure."""
    workout_id: int
    reverse: bool
    leg_lengths: int
    matches: list[PatternMatch] = field(default_factory=list)
    error: float = 0.0              # mean relative error of the joint reading
    null_error: float = 0.0         # ...of "every rep was a single stroke"

    @property
    def margin(self) -> float:
        return self.null_error / max(self.error, 1e-9)


def _window_starts(k: int) -> range:
    return range(0, len(IM_ORDER) - k + 1)


def _fit_block(reps: list[tuple[int, pd.DataFrame]], leg_lengths: int,
               reverse: bool, profile: Profile) -> Block | None:
    """Choose every rep's window at once, by shortest path over window starts.

    Each rep is a column of candidate starting strokes, and the arcs between
    columns cost a little where the window jumps by more than one stroke — so of
    two readings that fit the times equally, the one that reads as a progression
    wins. With at most four candidates per rep this is exact, not a heuristic.
    """
    order = IM_ORDER[::-1] if reverse else IM_ORDER
    cols: list[tuple[int, pd.DataFrame, int, np.ndarray]] = []
    for rid, g in reps:
        if len(g) % leg_lengths:
            return None
        k = len(g) // leg_lengths
        if not 1 <= k <= len(IM_ORDER):
            return None
        legs = _leg_pace(g, k)
        if legs is None or legs.min() <= 0:
            return None
        cols.append((int(rid), g, k, legs))
    if not any(k >= MIN_LEGS for _, _, k, _ in cols):
        return None

    prev_cost: dict[int, float] = {}
    prev_k = 0
    back: list[dict[int, int]] = []
    for i, (_, _, k, legs) in enumerate(cols):
        cost: dict[int, float] = {}
        ptr: dict[int, int] = {}
        for j in _window_starts(k):
            own = _error(legs, tuple(order[j:j + k]), profile)
            if i == 0:
                cost[j], ptr[j] = own, -1
                continue
            best: tuple[float, int] | None = None
            for a, c in prev_cost.items():
                step = max(abs(j - a), abs((j + k) - (a + prev_k)))
                total = c + own + TRANSITION_COST * max(0, step - 1)
                if best is None or total < best[0]:
                    best = (total, a)
            cost[j], ptr[j] = best
        back.append(ptr)
        prev_cost, prev_k = cost, k

    j = min(prev_cost, key=lambda s: prev_cost[s])
    starts = [0] * len(cols)
    for i in range(len(cols) - 1, -1, -1):
        starts[i] = j
        j = back[i][j]

    block = Block(workout_id=int(cols[0][1]["workout_id"].iloc[0]),
                  reverse=reverse, leg_lengths=leg_lengths)
    errors, nulls = [], []
    for (rid, g, k, legs), start in zip(cols, starts):
        strokes = tuple(order[start:start + k])
        err = _error(legs, strokes, profile)
        errors.append(err)
        nulls.append(min(_error(legs, (s,) * k, profile) for s in IM_ORDER))
        block.matches.append(PatternMatch(
            workout_id=block.workout_id, rep_id=rid,
            set_id=int(g["set_id"].iloc[0]) if "set_id" in g.columns else 0,
            legs=strokes, leg_lengths=leg_lengths,
            leg_pace_s=[round(float(x), 2) for x in legs],
            idxs=[int(i) for i in g["idx"]],
            score=round(err, 4), margin=0.0, confidence=0.0,
            source=profile.source))
    block.error = float(np.mean(errors))
    block.null_error = float(np.mean(nulls))
    return block


def _grow(seed: PatternMatch, reps: dict[int, pd.DataFrame],
          profile: Profile) -> Block | None:
    """Extend a confident rep outwards while the neighbours still fit.

    Growth stops at the first rep that cannot be divided into legs of the block's
    distance, or that the block's profile fails to explain. A single-leg rep ends
    the growth in its direction, so a block can pick up the 50 that opens a ladder
    without running on through the freestyle set beyond it.
    """
    L = seed.leg_lengths
    order = sorted(reps)
    if seed.rep_id not in reps:
        return None
    reverse = seed.reverse

    def fits(g: pd.DataFrame) -> bool:
        if len(g) % L:
            return False
        k = len(g) // L
        if not 1 <= k <= len(IM_ORDER):
            return False
        legs = _leg_pace(g, k)
        if legs is None or legs.min() <= 0:
            return False
        ordering = IM_ORDER[::-1] if reverse else IM_ORDER
        best = min(_error(legs, tuple(ordering[j:j + k]), profile)
                   for j in _window_starts(k))
        return best <= (MAX_ERROR if k >= MIN_LEGS else EDGE_SINGLE_MAX_ERROR)

    at = order.index(seed.rep_id)
    lo = hi = at
    for step in (-1, 1):
        i = at
        while True:
            nxt = i + step
            if not 0 <= nxt < len(order) or order[nxt] != order[i] + step:
                break
            g = reps[order[nxt]]
            if not fits(g):
                break
            i = nxt
            if len(g) % L == 0 and len(g) // L < MIN_LEGS:
                break               # one single-leg rep per side, then stop
        lo, hi = (i, hi) if step < 0 else (lo, i)

    if hi - lo < 1:
        return None
    return _fit_block([(r, reps[r]) for r in order[lo:hi + 1]], L, reverse, profile)


def _score_block(block: Block) -> None:
    """Turn a block's joint fit into a per-rep confidence."""
    strength = min(0.06, 0.02 * (block.margin - BLOCK_MARGIN))
    for m in block.matches:
        conf = 0.92 - 2.5 * m.score + strength
        if m.source != "workout":
            conf -= 0.15
        if len(m.legs) < MIN_LEGS:
            # One leg agreeing with the profile is the thinnest evidence here. It
            # is only worth reporting because the reps around it are strong.
            conf -= 0.18
        m.margin = round(block.margin, 2)
        m.confidence = round(min(0.95, max(0.35, conf)), 3)


# --- ladders ----------------------------------------------------------------
# Everything above reads strokes from pace, and on some days pace cannot. The
# 2026-09-13 practice held an IM ladder in 25s — 25 fly, 50 fly/back, 75, 100 IM,
# then back down dropping fly — and every rep of it failed: that day's butterfly
# went 25.6 s against a 25.6 s freestyle leg, and back and breast sat together at
# 30, so "it was all one stroke" fit each rep as well as any window did. No seed,
# so no block, so nothing.
#
# What the practice DID carry was shape. Seven consecutive reps of 1, 2, 3, 4, 3,
# 2, 1 legs is written down as a ladder, and a ladder over the medley order has
# almost nothing left to guess: climbing, each rep adds a stroke at one end;
# descending, each drops one from an end. Which end, and which way round the
# order runs, is at most eight readings, and each names every length outright.
#
# Shape alone cannot tell it from a freestyle ladder, and that practice swam one
# straight after. What does is the one pace fact that holds for this swimmer on
# every day in the history: freestyle is the fastest stroke. So the lengths the
# reading calls free must be clearly faster than the rest. Across the history the
# IM ladders put their non-free lengths 1.2-1.5x their free ones; the freestyle
# ladders of the same shape sit within a few percent.
LADDER_MIN_REPS = 4        # the full medley at the top, and three rungs around it
LADDER_MIN_GAP = 1.10      # non-free lengths against free ones, median to median
# Four per-stroke medians will always fit better than one, so the reading has to
# beat "every length was one stroke" by more than that freedom buys on noise.
LADDER_MARGIN = 1.5
# 2026-11-18 swam the pyramid both ways: 25, 50, 75, 100, 100, 75, 50, 25, the
# second time through led by back (back, breast, free, fly). So a pyramid can have
# TWO peaks, which counts only with a three-leg rung outside each, since bare 100
# IMs side by side are a 2x100. And its order can start anywhere in the medley;
# that adds readings, so a rotated one needs most of a pyramid's shape behind it
# and carries the same handicap as a reverse medley.
LADDER_ROTATED_MIN_RUNGS = 6
# A whole pyramid holds only two free lengths, one of them tired at the top, so the
# gap to the other strokes reads small. Its shape has earned a lower bar; a free
# pyramid of the same shape still sits within a few percent.
LADDER_PYRAMID_MIN_GAP = 1.05
LADDER_PYRAMID_MARGIN = 1.3
# ...but only against the DAY's freestyle too. 2026-07-06 swam a pyramid of free
# 50s at 21-26 s, whose fastest lengths alone clear the two bars above.
LADDER_PYRAMID_MIN_DAY_RATIO = 1.15
# The 2026-09-13 ladder came down 75 back/breast/free, then 50 breast/free and
# the last 25 free with no stop at the wall between them — 29.6, 22.4, 16.0, one
# unbroken swim to the watch. So a rep may hold two neighbouring rungs back to
# back and is read as both. Never more than two: three rungs in one swim is a
# longer rep that happens to divide, not a ladder.
# 2026-12-09 swam 25, 50, 75, 100 IM, then a lone 25 free (24.0 s, 10 s after the
# 100), then came down 75 back/breast/free, 50 breast/free, 25 free. The lone
# length broke the walk down, so only the climb was read and the descent went
# down as free. One single length between rungs ON THE WAY DOWN is stepped over
# and left to the per-length classifier; it never counts as a rung, and a stray
# where the next rung would itself be one length is not a stray but the rung.
# A ladder that needed one has less shape behind it, so it is read strictly: no
# rotated orders, no lower pyramid bar. Without that, 9/13 and 9/16 read their
# freestyle pyramids (with a stray after a long break) as breast-led medleys, and
# letting the climb step over one read 8/19 as a reverse ladder with a 20.8 fly.
LADDER_MAX_STRAYS = 1


@dataclass
class _Rung:
    rep_id: int
    g: pd.DataFrame
    k: int                          # legs
    part: int = 0                   # 1 or 2 where the rep held two rungs


def _rung(g: pd.DataFrame, L: int, k: int, part: int = 0) -> _Rung | None:
    """Records `g` as a `k`-leg rung of `L` lengths per leg, or None if not one."""
    if not 1 <= k <= len(IM_ORDER) or len(g) != k * L:
        return None
    legs = _leg_pace(g, k)
    if legs is None or legs.min() <= 0:
        return None
    return _Rung(int(g["rep_id"].iloc[0]), g, k, part)


def _two_rungs(g: pd.DataFrame, L: int, k: int, step: int) -> list[_Rung] | None:
    """One rep read as rung `k` and rung `k - 1`, in the order they were swum.

    Walking away from the peak, the `k`-leg rung is the nearer one: on the way
    down (`step` > 0) it comes first in the rep, on the way up it comes last.
    """
    if k < 2 or len(g) != (2 * k - 1) * L:
        return None
    if step > 0:
        pair = [_rung(g.iloc[:k * L], L, k, 1), _rung(g.iloc[k * L:], L, k - 1, 2)]
    else:
        cut = (k - 1) * L
        pair = [_rung(g.iloc[:cut], L, k - 1, 1), _rung(g.iloc[cut:], L, k, 2)]
    return None if any(r is None for r in pair) else pair


def _shoulder(g: pd.DataFrame | None, L: int, step: int) -> bool:
    """Whether a rep can be the three-leg rung beside a peak."""
    n = len(IM_ORDER) - 1
    return g is not None and (_rung(g, L, n) is not None
                              or _two_rungs(g, L, n, step) is not None)


def _find_ladders(w: pd.DataFrame) -> list[tuple[int, list[_Rung], int]]:
    """Runs of consecutive reps that climb to a full medley and/or descend from one.

    Each run is built outwards from a four-leg rep, one leg fewer per rung in both
    directions, where a rep is one rung or two swum back to back. Two four-leg
    reps side by side are a `2x100 IM`, not a ladder, and this never joins them:
    the neighbour of a peak has to start with three legs.
    """
    reps = {int(rid): g.sort_values("idx") for rid, g in w.groupby("rep_id")}
    out: list[tuple[int, list[_Rung], int]] = []
    used: set[int] = set()
    n = len(IM_ORDER)
    for rid in sorted(reps):
        g = reps[rid]
        if rid in used or len(g) % n:
            continue
        L = len(g) // n
        peak = _rung(g, L, n)
        if peak is None:
            continue
        rungs = [peak]
        last = rid
        second = _rung(reps[rid + 1], L, n) if rid + 1 in reps else None
        if second is not None and _shoulder(reps.get(rid - 1), L, -1) \
                and _shoulder(reps.get(rid + 2), L, 1):
            rungs, last = [peak, second], rid + 1
        strays = 0
        for step in (-1, 1):
            k, r = n, (rid if step < 0 else last)
            while k > 1 and r + step in reps and r + step not in used:
                nxt_g = reps[r + step]
                one = _rung(nxt_g, L, k - 1)
                nxt = [one] if one is not None else _two_rungs(nxt_g, L, k - 1, step)
                if not nxt and step > 0 and strays < LADDER_MAX_STRAYS \
                        and len(nxt_g) == L \
                        and k - 1 > 1 and r + 2 * step in reps \
                        and r + 2 * step not in used:
                    # A lone length between two rungs is stepped over, not read.
                    after = reps[r + 2 * step]
                    one = _rung(after, L, k - 1)
                    nxt = [one] if one is not None else \
                        _two_rungs(after, L, k - 1, step)
                    if nxt:
                        strays += 1
                        r += step
                if not nxt:
                    break
                rungs = nxt + rungs if step < 0 else rungs + nxt
                k, r = k - len(nxt), r + step
        if len(rungs) >= LADDER_MIN_REPS:
            out.append((L, rungs, strays))
            used |= {x.rep_id for x in rungs}
    return out


def _read_ladder(L: int, rungs: list[_Rung],
                 day_free_s: float = float("nan"),
                 strict: bool = False) -> list[PatternMatch]:
    """Name every length of a ladder by its shape, or decline.

    Every reading the shape allows is scored the same way — each stroke's lengths
    against that stroke's own median — so they compete on equal terms, and the
    winner is then held to the two tests that separate a medley from a ladder of
    one stroke: freestyle clearly fastest, and a far better fit than no strokes
    at all.
    """
    n = len(IM_ORDER)
    top = next(i for i, r in enumerate(rungs) if r.k == n)
    readings: dict[tuple[tuple[str, ...], ...], bool] = {}
    for reverse in (False, True):
        order = IM_ORDER[::-1] if reverse else IM_ORDER
        for climb_drops_front in (False, True):
            for descent_drops_front in (False, True):
                wins = []
                for i, r in enumerate(rungs):
                    front = climb_drops_front if i < top else descent_drops_front
                    wins.append(tuple(order[n - r.k:]) if front else tuple(order[:r.k]))
                readings.setdefault(tuple(wins), reverse)
    if len(rungs) >= LADDER_ROTATED_MIN_RUNGS and not strict:
        for turn in range(1, n):
            order = IM_ORDER[turn:] + IM_ORDER[:turn]
            readings.setdefault(tuple(tuple(order[:r.k]) for r in rungs), True)

    def lengths(wins):
        for r, win in zip(rungs, wins):
            real = r.g
            for pos, pace in enumerate(real["pace_s"].to_numpy(dtype=float)):
                yield win[pos // L], pace

    def score(wins) -> tuple[float, dict[str, float], np.ndarray, np.ndarray]:
        pairs = list(lengths(wins))
        by = {s: np.array([p for t, p in pairs if t == s]) for s in IM_ORDER}
        med = {s: float(np.median(v)) for s, v in by.items() if len(v)}
        strokes = np.array([t for t, _ in pairs])
        paces = np.array([p for _, p in pairs])
        pred = np.array([med[t] for t in strokes])
        return float(np.mean(np.abs(paces - pred) / pred)), med, strokes, paces

    scored = []
    for wins, reverse in readings.items():
        err, med, strokes, paces = score(wins)
        scored.append((err * (REVERSE_PENALTY if reverse else 1.0), err, wins, med,
                       strokes, paces))
    scored.sort(key=lambda s: s[0])
    # Freestyle is fastest on every day of the history, so a reading that says
    # otherwise is out. Back-first and fly-first orders of one pyramid can fit
    # identically; this is what chooses between them.
    scored = [s for s in scored
              if len(s[3]) == n and min(s[3], key=s[3].get) == "freestyle"]
    if not scored:
        return []
    _, err, wins, med, strokes, paces = scored[0]

    # A rep read as two rungs has a rival the readings above never score: the same
    # records as ONE medley window. 2026-06-01 closed a 2x100 IM with 75s of
    # back/breast/free, and the last went 29.6, 28.0, 23.2 — reading that as
    # breast then free then free puts a 28.0 on freestyle. Where the single window
    # fits at least as well, the ladder stops short of that rep.
    def fit(p: np.ndarray, strokes: list[str]) -> float:
        pred = np.array([med[s] for s in strokes])
        return float(np.mean(np.abs(p - pred) / pred))

    pairs: dict[int, list[int]] = {}
    for i, r in enumerate(rungs):
        if r.part:
            pairs.setdefault(r.rep_id, []).append(i)
    # A pyramid complete down to the single 25 on BOTH sides has already said what
    # its rungs are, so the rival is only for a ladder with a loose end.
    whole_pyramid = rungs[0].k == 1 and rungs[-1].k == 1 and len(rungs) >= 2 * n - 1
    for i, j in ({} if whole_pyramid else pairs).values():
        both = pd.concat([rungs[i].g, rungs[j].g])
        whole = windows(len(both) // L)
        if not whole:
            continue
        p = both["pace_s"].to_numpy(dtype=float)
        split = [wins[x][pos // L] for x in (i, j) for pos in range(len(rungs[x].g))]
        single = min(fit(p, [s for s in legs for _ in range(L)]) for legs, _ in whole)
        if single <= fit(p, split):
            keep = rungs[:i] if i > top else rungs[j + 1:]
            return _read_ladder(L, keep, day_free_s, strict) \
                if len(keep) >= LADDER_MIN_REPS else []
    free = paces[strokes == "freestyle"]
    other = paces[strokes != "freestyle"]
    gap = float(np.median(other)) / float(np.median(free))
    overall = float(np.median(paces))
    null = float(np.mean(np.abs(paces - overall) / overall))
    margin = null / max(err, 1e-9)
    easier = (not strict and whole_pyramid and np.isfinite(day_free_s)
              and float(np.median(other)) >= LADDER_PYRAMID_MIN_DAY_RATIO * day_free_s)
    if gap < (LADDER_PYRAMID_MIN_GAP if easier else LADDER_MIN_GAP) \
            or margin < (LADDER_PYRAMID_MARGIN if easier else LADDER_MARGIN):
        return []

    # The shape names the strokes, so confidence rests on how clearly the pace
    # agrees: how far free stands off the rest, and how far clear of one stroke.
    base = (0.72 + min(0.1, 0.5 * max(0.0, gap - LADDER_MIN_GAP))
            + min(0.06, 0.03 * max(0.0, margin - LADDER_MARGIN)))
    out = []
    for r, win in zip(rungs, wins):
        real = r.g
        p = real["pace_s"].to_numpy(dtype=float)
        pred = np.array([med[win[pos // L]] for pos in range(len(p))])
        rung_err = float(np.mean(np.abs(p - pred) / pred))
        conf = base - 1.5 * rung_err - (0.18 if r.k < MIN_LEGS else 0.0)
        out.append(PatternMatch(
            workout_id=int(r.g["workout_id"].iloc[0]), rep_id=r.rep_id,
            set_id=int(r.g["set_id"].iloc[0]) if "set_id" in r.g.columns else 0,
            legs=win, leg_lengths=L,
            leg_pace_s=[round(float(x), 2) for x in _leg_pace(real, r.k)],
            idxs=[int(i) for i in r.g["idx"]], score=round(rung_err, 4),
            margin=round(margin, 2), confidence=round(min(0.9, max(0.35, conf)), 3),
            source="ladder", part=r.part))
    return out


def detect_patterns(df: pd.DataFrame,
                    ratios: dict[str, float] | None = None,
                    anchors: list[dict] | None = None) -> list[PatternMatch]:
    """Every rep in `df` that reads as a window of the medley order.

    Two passes, and the order is the point. First every rep is read on its own
    under strict margins, which finds the ones that can only be a medley window —
    a 200 IM, a 150 with the free dropped. Those become seeds. Each seed then
    grows outwards into the run of reps around it and the whole run is re-read
    together, which is what recovers the reps that are hopelessly ambiguous alone.

    A block is also the answer to a reporting problem. An IM ladder is one set in
    the swimmer's head and five reps of five different distances to `assign_sets`,
    which groups by distance and so splits it five ways. Every rep of a block
    carries the same `block` number, so the ladder can be shown as the one thing
    it was.
    """
    out: list[PatternMatch] = []
    if df.empty:
        return out
    if anchors is None:
        anchors = find_anchors(df)
    if ratios is None:
        ratios = learn_ratios(df)

    block_no = 0
    for _, w in df.groupby("workout_id", sort=True):
        # Ladders first, and without a profile: their evidence is shape, which
        # needs no reference pace, and a day whose pace cannot part the strokes
        # is exactly the day they are for.
        claimed: set[int] = set()
        for L, rungs, strays in _find_ladders(w):
            found = _read_ladder(L, rungs, float(np.percentile(w["pace_s"], 15)),
                                 strict=strays > 0)
            if not found:
                continue
            block_no += 1
            for m in found:
                m.block = block_no
                claimed.add(m.rep_id)
            out.extend(found)

        profile = profile_for(w, ratios, anchors)
        if profile is None:
            continue
        reps = {int(rid): g.sort_values("idx") for rid, g in w.groupby("rep_id")}
        seeds = [m for m in (match_rep(g, profile) for g in reps.values())
                 if m is not None]
        # Best-fitting seed first, so the strongest evidence claims its
        # neighbourhood before a weaker seed can take part of it.
        for seed in sorted(seeds, key=lambda m: m.score):
            if seed.rep_id in claimed:
                continue
            block_no += 1
            block = _grow(seed, reps, profile)
            if (block is not None and block.error <= MAX_ERROR
                    and block.margin >= BLOCK_MARGIN
                    and not (claimed & {m.rep_id for m in block.matches})):
                _score_block(block)
                for m in block.matches:
                    m.block = block_no
                    claimed.add(m.rep_id)
                out.extend(block.matches)
            else:
                seed.block = block_no
                claimed.add(seed.rep_id)
                out.append(seed)
        for rid, g in reps.items():
            if rid in claimed:
                continue
            # Two 125s with the rest between them folded into a length (10/22
            # lengths 42-51) arrive as one rep of ten; both halves must read.
            halves = [g] if len(g) != 2 * UNEVEN_LENGTHS else \
                [g.iloc[:UNEVEN_LENGTHS], g.iloc[UNEVEN_LENGTHS:]]
            found = [match_uneven(h, profile) for h in halves]
            if found and all(m is not None for m in found):
                block_no += 1
                for m in found:
                    m.block = block_no
                    out.append(m)
                claimed.add(rid)
                continue
            shaped = match_shape(g)
            if shaped is not None:
                block_no += 1
                shaped.block = block_no
                out.append(shaped)
                claimed.add(rid)

    out.sort(key=lambda m: (m.workout_id, m.idxs[0]))
    return out


# --- medleys read by shape ------------------------------------------------
# A 200 IM's free leg comes at the end of the swim and runs well off the free
# this swimmer finishes a 100 IM with, so a profile measured on the day's 100s
# misfits it: 12/7 lengths 32-39, legs 28.4 34.8 32.0 26.4 against 100-IM paces
# 27.2 32.0 32.0 21.6, fit 0.088 vs "all back" 0.094 -> no reading, all free.
# What still marks it is the shape, which needs no reference pace: free (last)
# the fastest leg, fly a little slower, back and breast clearly slowest of all.
# History-wide (25 yd, 8 or 16 lengths) this shape picks out 12 reps; 10 were
# already read as IMs, plus 12/7 (planned 200 IM) and 5/4 44-51 (unplanned,
# same day as a read 200 IM). The fly gap keeps out 3/22 79-86 (24.4 24.8 32.8
# 17.6: a "back" leg as fast as fly is free with a misplaced wall).
SHAPE_LEG_LENGTHS = (2, 4)      # 200 and 400 IMs; 100s have the anchors
SHAPE_SLOW_RATIO = 1.15         # back and breast legs against the free leg
SHAPE_FLY_RATIO = 1.03          # fly leg against the free leg
SHAPE_SLOW_OVER_FLY = 1.08      # back and breast legs against the fly leg
SHAPE_CONFIDENCE = 0.6


def match_shape(g: pd.DataFrame) -> PatternMatch | None:
    """Read an unbroken 200/400 as a medley from its leg order alone."""
    g = g.sort_values("idx")
    n = len(g)
    if n % 4 or n // 4 not in SHAPE_LEG_LENGTHS:
        return None
    legs = _leg_pace(g, 4)
    if legs is None:
        return None
    fly, back, breast, free = legs
    slow = min(back, breast)
    if not (free == legs.min() and slow >= SHAPE_SLOW_RATIO * free
            and fly >= SHAPE_FLY_RATIO * free and slow >= SHAPE_SLOW_OVER_FLY * fly):
        return None
    return PatternMatch(
        workout_id=int(g["workout_id"].iloc[0]), rep_id=int(g["rep_id"].iloc[0]),
        set_id=int(g["set_id"].iloc[0]) if "set_id" in g.columns else 0,
        legs=IM_ORDER, leg_lengths=n // 4,
        leg_pace_s=[round(float(x), 2) for x in legs],
        idxs=[int(i) for i in g["idx"]], score=0.0, margin=0.0,
        confidence=SHAPE_CONFIDENCE, source="shape")


# --- broken medleys ---------------------------------------------------------
# A 100 IM with a breather at the turn (2026-11-04, lengths 64-67: 27.2 29.6,
# 6.4 s, 36.0 23.2), or four fast 25s in medley order, is two or four reps to the
# watch, and each is too short to read alone: two lengths against six windows is
# how a descending 50 free reads as back/fly, so `match_rep` rightly refuses it.
# What makes it readable is that the same day holds whole 100 IMs, measuring this
# swimmer's four legs that day. So the reference is never history, and a day
# without two whole medleys never gets this reading.
BROKEN_MIN_REFERENCE = 2       # whole 100 IMs the day must hold
BROKEN_MAX_ERROR = 0.08        # mean |log ratio| against that day's legs
BROKEN_RIVAL_MARGIN = 1.5      # "all one stroke" must fit this much worse
BROKEN_MAX_REST_S = {2: 20.0, 4: 45.0}   # by reps: a breather; sprint-25 rest
BROKEN_CONFIDENCE = 0.6


def detect_broken(df: pd.DataFrame, matches: list[PatternMatch],
                  rounds: list | None = None) -> list[PatternMatch]:
    """100 IMs split across rests, on days that also swam whole ones.

    Only reps nothing else has read are considered, and they must total exactly
    four lengths as 2+2 or 1+1+1+1. Each piece is returned as its own match: a
    leg of a broken medley is a genuine swim off the wall, so a single 25 keeps
    its place in that stroke's rankings (see `label_patterns`).
    """
    out: list[PatternMatch] = []
    if df.empty:
        return out
    taken = {(m.workout_id, i) for m in matches for i in m.idxs}
    whole: dict[int, dict[tuple[int, ...], None]] = {}
    for m in matches:
        if m.is_medley and not m.reverse and len(m.idxs) == len(IM_ORDER):
            whole.setdefault(m.workout_id, {})[tuple(m.idxs)] = None
    for r in rounds or []:
        if len(r.idxs) == len(IM_ORDER):
            whole.setdefault(int(r.workout_id), {})[tuple(int(i) for i in r.idxs)] = None
    taken |= {(w, i) for w, reps in whole.items() for rep in reps for i in rep}

    block_no = max((m.block for m in matches), default=0)
    for wid, reference in whole.items():
        if len(reference) < BROKEN_MIN_REFERENCE:
            continue
        w = df[df["workout_id"] == wid].sort_values("idx")
        pace = dict(zip(w["idx"].astype(int), w["pace_s"].astype(float)))
        legs = np.median([[pace[i] for i in rep] for rep in reference
                          if all(i in pace for i in rep)], axis=0)
        reps = [g.sort_values("idx") for _, g in w.groupby("rep_id", sort=False)]
        reps = [g for g in reps
                if not any((wid, int(i)) in taken for i in g["idx"])]
        pos = 0
        while pos < len(reps):
            found = None
            for n in BROKEN_MAX_REST_S:
                run = reps[pos:pos + n]
                if len(run) == n and _broken_fits(run, legs, n):
                    found = run
                    break
            if found is None:
                pos += 1
                continue
            block_no += 1
            at = 0
            for g in found:
                k = len(g)
                out.append(PatternMatch(
                    int(wid), int(g["rep_id"].iloc[0]), int(g["set_id"].iloc[0]),
                    tuple(IM_ORDER[at:at + k]), 1,
                    [float(x) for x in g["pace_s"]],
                    [int(i) for i in g["idx"]], 0.0, 0.0,
                    BROKEN_CONFIDENCE, "workout", block_no))
                at += k
            pos += len(found)
    return out


def _broken_fits(run: list[pd.DataFrame], legs: np.ndarray, n: int) -> bool:
    """Whether these reps are one medley: contiguous, rested briefly, on its legs."""
    if sum(len(g) for g in run) != len(IM_ORDER) or {len(g) for g in run} != {4 // n}:
        return False
    idx = np.concatenate([g["idx"].to_numpy() for g in run])
    if (np.diff(idx) != 1).any():
        return False
    if any(float(g["rest_before_s"].iloc[0]) > BROKEN_MAX_REST_S[n] for g in run[1:]):
        return False
    p = np.concatenate([g["pace_s"].to_numpy(dtype=float) for g in run])
    if not np.all(np.isfinite(p)) or (p <= 0).any():
        return False
    fit = float(np.abs(np.log(p / legs)).mean())
    rival = float(np.abs(np.log(p / np.median(p))).mean())
    return fit <= BROKEN_MAX_ERROR and rival >= BROKEN_RIVAL_MARGIN * fit


# --- labelling --------------------------------------------------------------
def label_patterns(df: pd.DataFrame, matches: list[PatternMatch]) -> pd.DataFrame:
    """Write a matched rep's known stroke order over whatever was inferred.

    Inside a recognised pattern the strokes are not guesses — the order is what
    made it recognisable — so these labels replace the pace/cost prediction and
    carry the match's own confidence.

    Four columns come out of this, and they answer four different questions.
    `pattern` is what to CALL the rep (`IM`, `IM no fly`). `pattern_block` is
    which run of reps it belongs to, so a ladder can be shown as the one set it
    was. `mixed_rep` is whether the rep covered more than one stroke, which is
    what disqualifies it from a single-stroke personal best — a 150 of
    back/breast/free must not win the 150 backstroke. And `im_continuous` is the
    narrower question of whether it was a WHOLE medley, which is what qualifies it
    for the medley bests instead.
    """
    df = df.copy()
    for col, fill in (("pattern", None), ("pattern_block", 0),
                      ("mixed_rep", False)):
        if col not in df.columns:
            df[col] = fill
    if "im_continuous" not in df.columns:
        df["im_continuous"] = False
    if not matches:
        return df

    labels: dict[tuple[int, int], tuple[str, float, str, int, bool, bool]] = {}
    for m in matches:
        mixed = len(m.legs) >= MIN_LEGS
        for pos, idx in enumerate(m.idxs):
            labels[(m.workout_id, idx)] = (
                m.stroke_at(pos), m.confidence,
                # A single-leg member of a block is not a pattern, it is a rep
                # whose stroke the block happened to identify. Naming it one
                # would cost it its own personal best: the 50 fly that opens an
                # IM ladder is a genuine 50 fly and belongs in the 50 fly field,
                # while the 150 of back/breast/free beside it is not an event at
                # all. So the useful part — the stroke — is written either way,
                # and only a multi-stroke rep is named and set aside.
                m.name if mixed else None,
                m.block, m.is_medley, mixed)

    key = list(zip(df["workout_id"], df["idx"]))
    hit = [k in labels for k in key]
    if not any(hit):
        return df
    chosen = [labels[k] for k in key if k in labels]
    df.loc[hit, "predicted"] = [c[0] for c in chosen]
    df.loc[hit, "confidence"] = [c[1] for c in chosen]
    df.loc[hit, "pattern"] = [c[2] for c in chosen]
    df.loc[hit, "pattern_block"] = [c[3] for c in chosen]
    df.loc[hit, "im_continuous"] = [c[4] for c in chosen]
    df.loc[hit, "mixed_rep"] = [c[5] for c in chosen]

    # A rep that held two rungs of a ladder was two swims to the swimmer — the
    # turn between them just too short for the watch to call it rest. It is split
    # here, where it was recognised, so every later view (the set table, the
    # bests, the corrections editor) sees the 50 and the 25 rather than a 75.
    firsts = {(m.workout_id, m.idxs[0]) for m in matches if m.part == 2}
    if firsts:
        s = df.sort_values(["workout_id", "idx"])
        split = pd.Series([k in firsts for k in zip(s["workout_id"], s["idx"])],
                          index=s.index)
        changed = s["rep_id"].ne(s.groupby("workout_id")["rep_id"].shift(1))
        start = s.groupby("workout_id")["rep_id"].transform("min")
        new = (changed | split).groupby(s["workout_id"]).cumsum() + start - 1
        df.loc[s.index, "rep_id"] = new.astype(int)
        if "rep_lengths" in df.columns:
            df["rep_lengths"] = (df.groupby(["workout_id", "rep_id"])["idx"]
                                 .transform("size"))
    return df


def as_params(ratios: dict[str, float]) -> dict[str, dict[str, float]]:
    """The learned ratios, shaped for `model_params` so they persist."""
    return {"_stroke_ratio": dict(ratios)} if ratios else {}


def from_params(params: dict[str, dict[str, float]]) -> dict[str, float]:
    """Read the ratios back, ignoring a stored set that is not complete."""
    r = (params or {}).get("_stroke_ratio") or {}
    return {s: float(r[s]) for s in IM_ORDER} if all(s in r for s in IM_ORDER) else {}
