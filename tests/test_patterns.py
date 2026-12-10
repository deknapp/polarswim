"""Medley-order pattern recognition inside a rep, and across a block of reps."""

import numpy as np
import pandas as pd
import pytest

from polarswim import analyze, patterns

# This swimmer's measured profile from the 2026-09-11 practice, in seconds per
# 25 yd. Backstroke and breaststroke sit within 1.6 s of each other, which is the
# whole reason the ORDER has to do the identifying.
PROFILE = patterns.Profile(
    pace={"butterfly": 27.2, "backstroke": 32.8,
          "breaststroke": 31.2, "freestyle": 22.0},
    source="workout", free_pace_s=22.0)


def _rep(per_length, workout_id=1, rep_id=1, set_id=1, pool_m=22.86, start=0.0):
    """One unbroken rep from a list of per-length durations."""
    rows, t = [], start
    for i, d in enumerate(per_length, start=1):
        rows.append(dict(workout_id=workout_id, idx=i, start_offset_s=t,
                         duration_s=d, rep_id=rep_id, set_id=set_id,
                         pool_m=pool_m,
                         pace_s=d * (analyze.REFERENCE_LENGTH_M / pool_m)))
        t += d
    return pd.DataFrame(rows)


def _legs(strokes, per_leg=1, profile=PROFILE, jitter=0.0):
    """Per-length durations for a rep swum as `strokes`, `per_leg` lengths each."""
    out = []
    for n, s in enumerate(strokes):
        for j in range(per_leg):
            out.append(profile.pace[s] + jitter * (1 if (n + j) % 2 else -1))
    return out


def _workout(reps, workout_id=1):
    """Consecutive reps, numbered and with distinct indexes."""
    frames, idx, t = [], 1, 0.0
    for rid, per_length in enumerate(reps, start=1):
        f = _rep(per_length, workout_id=workout_id, rep_id=rid, set_id=rid, start=t)
        f["idx"] = range(idx, idx + len(f))
        idx += len(f)
        t = float(f["start_offset_s"].iloc[-1] + f["duration_s"].iloc[-1]) + 30.0
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


class TestGrammar:
    """The candidate patterns are the contiguous windows of the medley order."""

    def test_full_medley_both_directions(self):
        assert (analyze.IM_ORDER, False) in patterns.windows(4)
        assert (analyze.IM_ORDER[::-1], True) in patterns.windows(4)
        assert len(patterns.windows(4)) == 2

    def test_three_leg_windows_drop_one_end_stroke(self):
        forward = [legs for legs, rev in patterns.windows(3) if not rev]
        assert forward == [analyze.IM_ORDER[:3], analyze.IM_ORDER[1:]]

    def test_windows_are_contiguous_only(self):
        """fly/breast skips backstroke, so it is not a medley window."""
        assert all(("butterfly", "breaststroke") != legs
                   for legs, _ in patterns.windows(2))

    def test_one_leg_is_not_a_pattern(self):
        assert patterns.windows(1) == []

    @pytest.mark.parametrize("legs,name", [
        (analyze.IM_ORDER, "IM"),
        (analyze.IM_ORDER[::-1], "reverse IM"),
        (analyze.IM_ORDER[:3], "IM no free"),
        (analyze.IM_ORDER[1:], "IM no fly"),
        (("butterfly", "backstroke"), "fly/back"),
    ])
    def test_names_are_what_a_swimmer_would_write(self, legs, name):
        assert patterns.pattern_name(legs) == name


class TestLegSplitting:
    """A rep divides into equal legs, and only at distances people swim."""

    def test_a_200_splits_into_four_50s(self):
        legs = patterns._leg_pace(_rep([25.0] * 8), 4)
        assert legs is not None and len(legs) == 4

    def test_a_150_is_not_read_as_two_75s(self):
        """75 yd per stroke is not a shape anyone swims, so the split is refused."""
        assert patterns._leg_pace(_rep([25.0] * 6), 2) is None
        assert patterns._leg_pace(_rep([25.0] * 6), 3) is not None

    def test_uneven_division_is_refused(self):
        assert patterns._leg_pace(_rep([25.0] * 6), 4) is None

    def test_pace_is_normalised_to_the_reference_length(self):
        """A 50 m pool halves the per-reference-length pace of the same time."""
        short = patterns._leg_pace(_rep([30.0] * 4, pool_m=22.86), 4)
        long = patterns._leg_pace(_rep([30.0] * 4, pool_m=45.72), 4)
        assert long[0] == pytest.approx(short[0] / 2, rel=1e-6)


class TestSingleRepMatching:
    """What one rep can and cannot be claimed on its own evidence."""

    def test_a_200_im_is_recognised_alone(self):
        m = patterns.match_rep(_rep(_legs(analyze.IM_ORDER, per_leg=2)), PROFILE)
        assert m is not None
        assert m.name == "IM"
        assert m.legs == analyze.IM_ORDER
        assert m.leg_lengths == 2

    def test_a_150_with_the_free_dropped_is_recognised(self):
        m = patterns.match_rep(_rep(_legs(analyze.IM_ORDER[:3], per_leg=2)), PROFILE)
        assert m is not None and m.name == "IM no free"

    def test_a_75_with_the_fly_dropped_is_recognised(self):
        """Three 25s of back, breast, free — the shape asked for."""
        m = patterns.match_rep(_rep(_legs(analyze.IM_ORDER[1:])), PROFILE)
        assert m is not None and m.name == "IM no fly"

    def test_a_reverse_medley_is_recognised(self):
        m = patterns.match_rep(
            _rep(_legs(analyze.IM_ORDER[::-1], per_leg=2)), PROFILE)
        assert m is not None and m.name == "reverse IM"

    def test_a_uniform_rep_is_not_a_pattern(self):
        """Four equal 50s is a 200 of one stroke, whatever stroke that was."""
        assert patterns.match_rep(_rep([26.0] * 8), PROFILE) is None

    def test_a_descending_freestyle_swim_is_not_a_medley(self):
        """The commonest false positive: legs that get faster on purpose."""
        assert patterns.match_rep(_rep([25.0, 24.0, 23.0, 22.0]), PROFILE) is None

    def test_a_fading_freestyle_swim_is_not_a_reverse_medley(self):
        assert patterns.match_rep(_rep([22.0, 23.0, 24.0, 25.0]), PROFILE) is None

    def test_two_legs_alone_are_never_claimed(self):
        """A 50 that went 31.2 then 24.8 fits `back/fly` exactly and is far more
        likely a descending 50 free, so two legs need the block to be labelled."""
        m = patterns.match_rep(_rep([32.8, 27.2]), PROFILE)
        assert m is None

    def test_noise_within_a_leg_still_matches(self):
        m = patterns.match_rep(
            _rep(_legs(analyze.IM_ORDER, per_leg=2, jitter=1.2)), PROFILE)
        assert m is not None and m.name == "IM"

    def test_an_unusable_profile_matches_nothing(self):
        bad = patterns.Profile(pace={"freestyle": 22.0}, source="history")
        assert patterns.match_rep(_rep(_legs(analyze.IM_ORDER, per_leg=2)), bad) is None


class TestBlocks:
    """Reps that are ambiguous alone become identifiable together."""

    def _ladder(self):
        """The 2026-09-11 closing set: 50 fly, 100, 150, 200 IM, 150."""
        return _workout([
            _legs(analyze.IM_ORDER[:1], per_leg=2),      # 50 fly
            _legs(analyze.IM_ORDER[:2], per_leg=2),      # 100 fly/back
            _legs(analyze.IM_ORDER[:3], per_leg=2),      # 150 IM no free
            _legs(analyze.IM_ORDER, per_leg=2),          # 200 IM
            _legs(analyze.IM_ORDER[1:], per_leg=2),      # 150 IM no fly
        ])

    def test_an_im_ladder_is_read_end_to_end(self):
        found = patterns.detect_patterns(self._ladder(), ratios={}, anchors=[
            dict(workout_id=1, rep_id=4, reverse=False, pace=dict(PROFILE.pace))])
        assert [m.name for m in found] == [
            "fly", "fly/back", "IM no free", "IM", "IM no fly"]

    def test_the_whole_ladder_is_one_block(self):
        """Five reps of five distances are one set in the swimmer's head."""
        found = patterns.detect_patterns(self._ladder(), ratios={}, anchors=[
            dict(workout_id=1, rep_id=4, reverse=False, pace=dict(PROFILE.pace))])
        assert len({m.block for m in found}) == 1

    def test_the_two_leg_rep_is_carried_by_its_neighbours(self):
        """`fly/back` is unidentifiable alone and identified inside the block."""
        rep = _rep(_legs(analyze.IM_ORDER[:2], per_leg=2))
        assert patterns.match_rep(rep, PROFILE) is None
        found = patterns.detect_patterns(self._ladder(), ratios={}, anchors=[
            dict(workout_id=1, rep_id=4, reverse=False, pace=dict(PROFILE.pace))])
        carried = [m for m in found if m.rep_id == 2][0]
        assert carried.legs == analyze.IM_ORDER[:2]

    def test_a_block_does_not_swallow_a_freestyle_set(self):
        """Six 100s of freestyle next to a 200 IM stay freestyle."""
        df = _workout([_legs(analyze.IM_ORDER, per_leg=2)]
                      + [[22.0] * 4] * 6)
        found = patterns.detect_patterns(df, ratios={}, anchors=[
            dict(workout_id=1, rep_id=1, reverse=False, pace=dict(PROFILE.pace))])
        assert [m.name for m in found] == ["IM"]

    def test_confidence_is_lower_without_a_profile_from_the_day(self):
        df = _workout([_legs(analyze.IM_ORDER, per_leg=2)])
        ratios = {s: PROFILE.pace[s] / PROFILE.pace["freestyle"]
                  for s in analyze.IM_ORDER}
        local = patterns.detect_patterns(df, ratios=ratios, anchors=[
            dict(workout_id=1, rep_id=1, reverse=False, pace=dict(PROFILE.pace))])
        borrowed = patterns.detect_patterns(df, ratios=ratios, anchors=[])
        assert borrowed and local
        assert borrowed[0].confidence < local[0].confidence


class TestLadders:
    """An IM ladder named by its shape, on a day pace alone cannot read it."""

    # The 2026-09-13 practice as the watch recorded it: 25 fly, 50 fly/back, 75,
    # 100 IM, then back down dropping fly. Fly went 25.6 against a 25.6 free leg,
    # so no rep of it is a medley on pace. The 50 breast/free and the last 25 free
    # were swum straight through, so the watch saw one rep: 29.6, 22.4, 16.0.
    IM_LADDER = [[27.2], [28.8, 30.4], [28.8, 30.4, 30.4], [25.6, 30.4, 28.8, 25.6],
                 [33.6, 26.4, 24.0], [29.6, 22.4, 16.0]]
    EXTRA_25 = [[27.2]]
    # ...and the freestyle ladder swum after it, the same shape climbing.
    FREE_LADDER = [[24.8], [25.6, 24.8], [24.8, 21.6, 24.8], [26.4, 22.4, 22.4, 27.2]]

    def _detect(self, reps):
        return patterns.detect_patterns(_workout(reps), ratios={}, anchors=[])

    def test_the_ladder_is_read_with_no_profile_at_all(self):
        found = self._detect(self.IM_LADDER)
        assert [m.name for m in found] == [
            "fly", "fly/back", "IM no free", "IM", "IM no fly", "breast/free", "free"]
        assert len({m.block for m in found}) == 1

    def test_two_rungs_swum_without_a_rest_are_split_apart(self):
        """50 breast/free then 25 free, straight through, is a 50 and a 25."""
        df = _workout(self.IM_LADDER + self.EXTRA_25)
        df["predicted"] = "freestyle"
        df["confidence"] = 0.5
        out = patterns.label_patterns(
            df, patterns.detect_patterns(df, ratios={}, anchors=[]))
        tail = out[out["idx"].isin([14, 15, 16])]
        assert tail["predicted"].tolist() == ["breaststroke", "freestyle", "freestyle"]
        assert tail["pattern"].tolist()[:2] == ["breast/free", "breast/free"]
        assert tail["rep_id"].tolist() == [6, 6, 7]
        # ...and every rep after it moves along by one.
        assert out.loc[out["idx"] == 17, "rep_id"].item() == 8

    def test_a_medley_75_is_not_split_into_two_rungs(self):
        """2026-06-01: 100 IM, then two 75s of back/breast/free. The last went
        29.6, 28.0, 23.2 — slow, slow, fast — which is one window, not a 50
        breast/free and a 25 free."""
        assert self._detect([[26.4, 28.8, 29.6, 24.0], [26.4, 29.6, 24.0],
                             [29.6, 28.0, 23.2]]) == []

    def test_a_lone_25_between_rungs_does_not_stop_the_descent(self):
        """2026-12-09 as recorded: the climb, the 100 IM, a lone 25 free, then
        75 back/breast/free, 50 breast/free, 25 free."""
        found = self._detect([[26.4], [28.0, 30.4], [31.2, 30.4, 32.0],
                              [27.2, 30.4, 29.6, 22.4], [24.0],
                              [28.8, 27.2, 22.4], [32.0, 20.8], [21.6]])
        assert [m.name for m in found] == [
            "fly", "fly/back", "IM no free", "IM", "IM no fly", "breast/free", "free"]
        assert 5 not in {m.rep_id for m in found}
        assert len({m.block for m in found}) == 1

    def test_only_one_stray_length_is_stepped_over(self):
        found = self._detect([[26.4], [28.0, 30.4], [31.2, 30.4, 32.0],
                              [27.2, 30.4, 29.6, 22.4], [24.0],
                              [28.8, 27.2, 22.4], [23.0], [32.0, 20.8], [21.6]])
        assert [m.name for m in found][-1] == "IM no fly"

    def test_a_freestyle_pyramid_with_a_stray_is_not_a_rotated_medley(self):
        """2026-09-13 as recorded: a free pyramid with a lone 29.6 after a
        three-minute break at the top."""
        assert self._detect([[24.8], [25.6, 24.8], [24.8, 21.6, 24.8],
                             [26.4, 22.4, 22.4, 27.2], [29.6], [23.2, 20.8, 20.8],
                             [24.8, 20.8], [25.6]]) == []

    def test_no_stray_is_stepped_over_on_the_climb(self):
        assert self._detect([[26.4], [28.0, 30.4], [24.0], [31.2, 30.4, 32.0],
                             [27.2, 30.4, 29.6, 22.4]]) == []

    def test_a_freestyle_ladder_of_the_same_shape_is_not_a_medley(self):
        assert self._detect(self.FREE_LADDER) == []

    def test_only_the_medley_ladder_is_claimed_when_both_are_swum(self):
        found = self._detect(self.IM_LADDER + self.EXTRA_25 + self.FREE_LADDER)
        assert sorted({m.rep_id for m in found}) == list(range(1, 7))

    def test_a_ladder_needs_its_full_medley(self):
        """25-50-75 without the 100 IM at the top is too little shape to name."""
        assert self._detect(self.IM_LADDER[:3]) == []

    def test_repeated_medleys_are_not_a_ladder(self):
        """Two 100 IMs side by side are a 2x100, and neither is a rung of the other."""
        im = [27.2, 32.8, 31.2, 22.0]
        assert self._detect([im, im, [22.0] * 3, [22.0] * 2]) == []

    # 2026-11-18 as recorded. The opening 25 and 50 ran together both times.
    PYRAMID = [[30.4, 29.6, 29.6], [27.2, 33.6, 30.4], [28.8, 32.0, 28.8, 28.8],
               [28.8, 32.0, 31.2, 25.6], [28.8, 33.6, 28.0], [30.4, 31.2], [26.4]]
    BACK_LED = [[34.4, 36.0, 28.8], [36.0, 29.6, 23.2], [36.0, 30.4, 25.6, 24.8],
                [33.6, 29.6, 24.8, 27.2], [35.2, 27.2, 21.6], [35.2, 25.6], [35.2]]

    def test_a_pyramid_may_have_two_peaks(self):
        # The day's freestyle, swum first, is what the strokes are slow against.
        found = self._detect([[23.0] * 6] * 4 + self.PYRAMID)
        assert [m.name for m in found] == [
            "fly", "fly/back", "IM no free", "IM", "IM", "IM no free", "fly/back", "fly"]

    def test_a_pyramid_may_start_its_medley_on_another_stroke(self):
        found = self._detect(self.BACK_LED)
        assert [m.name for m in found][2:5] == [
            "IM no fly", "back/breast/free/fly", "back/breast/free/fly"]
        assert found[0].legs == ("backstroke",)

    def test_a_freestyle_pyramid_of_that_shape_is_not_a_medley(self):
        free = [[24.8, 24.0, 24.4], [24.0, 24.8, 24.2], [24.4, 24.0, 24.8, 24.2],
                [24.2, 24.6, 24.0, 24.4], [24.0, 24.4, 24.8], [24.2, 24.6], [24.4]]
        assert self._detect(free) == []

    def test_a_quick_pyramid_with_nothing_slower_around_it_is_not_a_medley(self):
        """2026-07-06: free 50s at 21-26 s, the same shape, fastest lengths apart."""
        quick = [[24.8, 24.8, 22.4, 22.4, 21.6, 24.0], [24.0, 22.4, 23.2, 24.8, 26.4, 25.6],
                 [24.8, 21.6, 22.4, 25.6, 23.2, 24.0, 23.2, 24.8],
                 [22.4, 20.8, 22.4, 23.2, 23.2, 24.8, 24.0, 22.4],
                 [22.4, 20.8, 22.4, 25.6, 23.2, 24.0], [22.4, 20.8, 22.4, 25.6], [24.0, 23.2]]
        assert self._detect(quick) == []

    def test_a_short_ladder_is_not_read_in_a_rotated_order(self):
        assert self._detect([[36.0, 29.0], [36.0, 29.6, 23.2], [36.0, 30.4, 25.6, 24.8]]) == []


class TestProfile:
    """Where the per-stroke reference times come from."""

    def test_an_anchor_needs_a_real_medley_gap(self):
        """A descending 300 freestyle passes 'last leg fastest' and is not an IM."""
        df = _workout([[25.9, 25.9, 24.5, 24.5, 24.8, 24.8, 21.9, 21.9]])
        assert patterns.find_anchors(df) == []

    def test_a_sprint_finish_on_a_free_100_is_not_an_anchor(self):
        """10/6: 23.2 21.6 22.4 then a real 17.6. Against its own last leg the
        first three look like fly/back/breast; against the day's free they are
        free."""
        df = _workout([[23.2, 21.6, 22.4, 17.6]])
        df["free_ref_s"] = 22.4
        assert patterns.find_anchors(df) == []
        real = _workout([_legs(analyze.IM_ORDER)])
        real["free_ref_s"] = 22.4
        assert len(patterns.find_anchors(real)) == 1

    def test_a_real_medley_anchors(self):
        df = _workout([_legs(analyze.IM_ORDER, per_leg=2)])
        anchors = patterns.find_anchors(df)
        assert len(anchors) == 1
        assert anchors[0]["pace"]["butterfly"] == pytest.approx(27.2, abs=0.1)

    def test_ratios_are_relative_to_freestyle(self):
        df = _workout([_legs(analyze.IM_ORDER, per_leg=2)])
        ratios = patterns.learn_ratios(df)
        assert ratios["freestyle"] == pytest.approx(1.0)
        assert ratios["backstroke"] == pytest.approx(32.8 / 22.0, rel=1e-3)

    def test_ratios_survive_a_round_trip_through_params(self):
        ratios = {s: 1.3 for s in analyze.IM_ORDER}
        assert patterns.from_params(patterns.as_params(ratios)) == ratios

    def test_an_incomplete_stored_ratio_set_is_ignored(self):
        assert patterns.from_params({"_stroke_ratio": {"freestyle": 1.0}}) == {}

    def test_a_workout_anchor_beats_history(self):
        df = _workout([_legs(analyze.IM_ORDER, per_leg=2)])
        p = patterns.profile_for(df, {s: 1.3 for s in analyze.IM_ORDER}, [
            dict(workout_id=1, rep_id=1, reverse=False, pace=dict(PROFILE.pace))])
        assert p.source == "workout"
        assert p.pace["backstroke"] == pytest.approx(32.8)

    def test_history_ratios_scale_to_the_workout(self):
        df = _workout([[40.0] * 4])
        p = patterns.profile_for(df, {"freestyle": 1.0, "butterfly": 1.3,
                                      "backstroke": 1.35, "breaststroke": 1.35}, [])
        assert p.source == "history"
        assert p.pace["butterfly"] == pytest.approx(40.0 * 1.3, rel=1e-3)


class TestLabelling:
    """What a match writes back onto the lengths."""

    def test_legs_are_labelled_in_medley_order(self):
        df = _workout([_legs(analyze.IM_ORDER, per_leg=2)])
        df["predicted"] = "freestyle"
        df["confidence"] = 0.5
        found = patterns.detect_patterns(df, ratios={}, anchors=[
            dict(workout_id=1, rep_id=1, reverse=False, pace=dict(PROFILE.pace))])
        out = patterns.label_patterns(df, found)
        assert out["predicted"].tolist() == [
            "butterfly", "butterfly", "backstroke", "backstroke",
            "breaststroke", "breaststroke", "freestyle", "freestyle"]
        assert out["pattern"].unique().tolist() == ["IM"]
        assert out["im_continuous"].all()

    def test_a_partial_window_is_not_a_whole_medley(self):
        """A 150 of back/breast/free is three strokes of ordinary swimming, so
        its reps stay eligible for their own personal bests."""
        df = _workout([_legs(analyze.IM_ORDER[1:], per_leg=2)])
        df["predicted"] = "freestyle"
        df["confidence"] = 0.5
        out = patterns.label_patterns(df, patterns.detect_patterns(
            df, ratios={}, anchors=[dict(workout_id=1, rep_id=1, reverse=False,
                                         pace=dict(PROFILE.pace))]))
        assert out["pattern"].unique().tolist() == ["IM no fly"]
        assert not out["im_continuous"].any()

    def test_labelling_nothing_still_adds_the_columns(self):
        df = _workout([[22.0] * 4])
        df["predicted"] = "freestyle"
        df["confidence"] = 0.5
        out = patterns.label_patterns(df, [])
        assert {"pattern", "pattern_block", "im_continuous"} <= set(out.columns)
        assert out["pattern"].isna().all()

    def test_an_empty_frame_is_handled(self):
        assert patterns.detect_patterns(pd.DataFrame()) == []


class TestPipelineWiring:
    """The pattern labels have to survive everything that runs after them."""

    def _analysed(self):
        """An IM ladder, labelled as the pipeline would label it."""
        df = _workout([
            _legs(analyze.IM_ORDER[:2], per_leg=2),
            _legs(analyze.IM_ORDER[:3], per_leg=2),
            _legs(analyze.IM_ORDER, per_leg=2),
        ])
        df["predicted"] = "freestyle"
        df["confidence"] = 0.5
        found = patterns.detect_patterns(df, ratios={}, anchors=[
            dict(workout_id=1, rep_id=3, reverse=False, pace=dict(PROFILE.pace))])
        return patterns.label_patterns(df, found)

    def test_rep_consistency_does_not_collapse_a_pattern(self):
        """A 150 of back/breast/free changes stroke twice without stopping, which
        is exactly what the majority rule would erase."""
        df = self._analysed()
        out = analyze.enforce_rep_consistency(df)
        for _, g in out.groupby("rep_id"):
            assert g["predicted"].nunique() == len(g["pattern"].iloc[0].split("/")) \
                or g["pattern"].iloc[0].startswith("IM")
        assert out.loc[out["rep_id"] == 2, "predicted"].tolist() == [
            "butterfly", "butterfly", "backstroke", "backstroke",
            "breaststroke", "breaststroke"]

    def test_a_multi_stroke_rep_is_marked_mixed(self):
        df = self._analysed()
        assert df["mixed_rep"].all()

    def test_a_single_leg_member_is_not_named_a_pattern(self):
        """The 50 fly that opens a ladder is a genuine 50 fly: it keeps its own
        stroke, stays eligible for its own best, and is not called a pattern."""
        df = _workout([
            _legs(analyze.IM_ORDER[:1], per_leg=2),
            _legs(analyze.IM_ORDER, per_leg=2),
        ])
        df["predicted"] = "freestyle"
        df["confidence"] = 0.5
        out = patterns.label_patterns(df, patterns.detect_patterns(
            df, ratios={}, anchors=[dict(workout_id=1, rep_id=2, reverse=False,
                                         pace=dict(PROFILE.pace))]))
        first = out[out["rep_id"] == 1]
        assert first["predicted"].tolist() == ["butterfly", "butterfly"]
        assert first["pattern"].isna().all()
        assert not first["mixed_rep"].any()


class TestUnevenMedley:
    """A 125 IM swims one stroke for 50, so it has five records and no equal legs."""

    def _ref(self, df, ref=24.0):
        df["free_ref_s"] = ref
        return df

    def test_a_125_im_is_read_by_its_fast_free_finish(self):
        # 10/22 lengths 22-26: 50 fly / 25 back / 25 breast / 25 free.
        m = patterns.match_uneven(self._ref(_rep([28.0, 27.2, 29.6, 28.8, 22.4])), PROFILE)
        assert m is not None and m.is_medley
        assert [m.label_for(i) for i in range(1, 6)] == [
            "butterfly", "butterfly", "backstroke", "breaststroke", "freestyle"]

    def test_a_50_free_finish_doubles_the_free(self):
        m = patterns.match_uneven(self._ref(_rep([28.0, 31.2, 31.2, 23.2, 24.8])), PROFILE)
        assert m is not None and m.per_length[-2:] == ("freestyle", "freestyle")

    def test_steady_free_and_a_sprint_finish_on_free_pace_are_not_medleys(self):
        assert patterns.match_uneven(self._ref(_rep([24.0] * 5)), PROFILE) is None
        # Slow lengths that are only ordinary free for the day: not a medley.
        assert patterns.match_uneven(
            self._ref(_rep([25.6, 24.8, 25.6, 24.8, 20.0]), ref=24.0), PROFILE) is None

    def test_two_125s_polar_ran_together_are_both_read(self):
        reps = [[26.4, 30.4, 29.6, 33.6, 22.4, 38.4, 30.4, 31.2, 30.4, 24.0]]
        w = self._ref(_workout(reps))
        found = [m for m in patterns.detect_patterns(
            w, {s: v / 22.0 for s, v in PROFILE.pace.items()}, []) if m.per_length]
        assert [m.idxs for m in found] == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]


# --- broken medleys ---------------------------------------------------------
# The real 2026-11-04 times: four whole 100 IMs, a 100 IM broken at the turn, and
# four fast 25s in medley order.
def _broken_day(extra: list[tuple[list[float], float]]) -> tuple[pd.DataFrame, list]:
    whole = [[27.2, 28.8, 30.4, 27.2], [26.4, 28.8, 29.6, 22.4],
             [27.2, 28.8, 30.4, 23.2], [24.0, 29.6, 32.8, 24.8]]
    rows, matches, idx = [], [], 1
    rep = 0
    for paces, rest in [(w, 40.0) for w in whole] + extra:
        rep += 1
        idxs = list(range(idx, idx + len(paces)))
        for pos, p in enumerate(paces):
            rows.append(dict(workout_id=1, idx=idx, rep_id=rep, set_id=1, pace_s=p,
                             rest_before_s=rest if pos == 0 else 0.0))
            idx += 1
        if rep <= len(whole):
            matches.append(patterns.PatternMatch(1, rep, 1, tuple(patterns.IM_ORDER), 1, paces, idxs,
                                           0.0, 0.0, 0.7, "workout"))
    return pd.DataFrame(rows), matches


def test_a_100_im_broken_at_the_turn_is_read_from_the_days_own_medleys():
    df, whole = _broken_day([([27.2, 29.6], 40.0), ([36.0, 23.2], 6.4)])
    got = patterns.detect_broken(df, whole)
    assert [m.legs for m in got] == [("butterfly", "backstroke"),
                                     ("breaststroke", "freestyle")]


def test_four_fast_25s_in_medley_order_are_read_as_one_medley():
    df, whole = _broken_day([([24.0], 60.0), ([30.4], 10.4), ([29.6], 37.6), ([22.4], 7.2)])
    got = patterns.detect_broken(df, whole)
    assert [m.legs for m in got] == [("butterfly",), ("backstroke",),
                                     ("breaststroke",), ("freestyle",)]
    assert not any(m.is_medley for m in got)      # each is a real 25 off the wall


def test_free_50s_with_a_breather_are_not_a_broken_medley():
    df, whole = _broken_day([([23.2, 24.0], 40.0), ([23.2, 24.0], 6.4)])
    assert patterns.detect_broken(df, whole) == []


def test_a_long_rest_is_two_swims_not_a_broken_medley():
    df, whole = _broken_day([([27.2, 29.6], 40.0), ([30.4, 23.2], 60.0)])
    assert patterns.detect_broken(df, whole) == []


def test_one_whole_medley_is_too_little_to_measure_a_broken_one():
    df, whole = _broken_day([([27.2, 29.6], 40.0), ([36.0, 23.2], 6.4)])
    assert patterns.detect_broken(df, whole[:1]) == []


class TestShape:
    """A 200 IM read from leg order when the day's 100-IM paces misfit it."""

    def test_200_im_with_a_tired_free_leg(self):
        # 2026-12-07 lengths 32-39.
        m = patterns.match_shape(_rep([29.6, 27.2, 34.4, 35.2, 28.8, 35.2, 25.6, 27.2]))
        assert m is not None and m.legs == analyze.IM_ORDER and m.leg_lengths == 2

    def test_free_200_with_a_slow_middle_is_not_a_medley(self):
        # 3/22 79-86: a "back" leg as fast as the fly leg.
        assert patterns.match_shape(_rep([24.4, 24.4, 24.8, 24.8, 32.8, 32.8, 17.6, 17.6])) is None

    def test_even_free_200_is_not_a_medley(self):
        assert patterns.match_shape(_rep([26.0] * 8)) is None

    def test_100s_are_left_to_the_anchors(self):
        assert patterns.match_shape(_rep([27.2, 32.0, 32.0, 21.6])) is None

    def test_detect_patterns_falls_back_to_shape(self):
        df = _workout([[26.4, 31.2, 32.0, 24.8], [27.2, 32.0, 32.0, 21.6],
                       [29.6, 27.2, 34.4, 35.2, 28.8, 35.2, 25.6, 27.2]])
        found = {m.rep_id: m for m in patterns.detect_patterns(df, {})}
        assert 3 in found and found[3].legs == analyze.IM_ORDER
