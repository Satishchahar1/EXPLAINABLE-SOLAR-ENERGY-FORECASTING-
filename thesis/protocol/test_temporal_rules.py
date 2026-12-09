"""Adversarial synthetic checks. No real PVOD file is opened by this test suite."""
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import unittest

from temporal_rules import (STEP, HORIZONS, target_time, earliest_origin, eligible_training_target,
    assert_oof_provenance, eligible_calibration, nwp_is_available, lag_times, rolling_times,
    conformal_radius, clipped_interval, DelayedACI, common_cohort, moving_day_blocks,
    first_inner_training_count, eligible_final_selection_target)

TZ = timezone(timedelta(hours=8))
B = datetime(2018, 9, 1, tzinfo=TZ)
J = datetime(2019, 1, 1, tzinfo=TZ)


class TemporalProtocolTests(unittest.TestCase):
    def test_direct_horizons(self):
        self.assertEqual([(target_time(B, h) - B).total_seconds() / 3600 for h in HORIZONS], [1, 3, 24])

    def test_reject_unsupported_horizon(self):
        with self.assertRaises(ValueError): target_time(B, 1)

    def test_reject_naive_timestamp(self):
        with self.assertRaises(ValueError): target_time(datetime(2018, 9, 1), 4)

    def test_fold_training_cannot_use_previous_month_tail_at_first_origin(self):
        for h in HORIZONS:
            cutoff = earliest_origin(B, h)
            self.assertTrue(eligible_training_target(cutoff - STEP, B, h))
            self.assertFalse(eligible_training_target(cutoff, B, h))
            self.assertFalse(eligible_training_target(B - STEP, B, h))

    def test_oof_rejects_posthoc_hyperparameter_selection(self):
        t = earliest_origin(B, 96)
        with self.assertRaises(ValueError): assert_oof_provenance(t, B, 96, t - STEP, B + STEP)

    def test_oof_accepts_earlier_fit_and_selection(self):
        t = earliest_origin(B, 12)
        assert_oof_provenance(t, B, 12, t - STEP, t - STEP)

    def test_oof_rejects_misaligned_target(self):
        with self.assertRaises(ValueError): assert_oof_provenance(B, B + STEP, 4, B - STEP, B - STEP)

    def test_calibration_freezes_before_first_january_origin(self):
        for h in HORIZONS:
            cutoff = earliest_origin(J, h)
            self.assertTrue(eligible_calibration(cutoff - STEP, J, h))
            self.assertFalse(eligible_calibration(cutoff, J, h))
            self.assertFalse(eligible_calibration(J - STEP, J, h))
            self.assertFalse(eligible_calibration(J, J, h))

    def test_calibration_rejects_november(self):
        self.assertFalse(eligible_calibration(datetime(2018, 11, 30, 23, 45, tzinfo=TZ), J, 4))

    def test_nwp_fails_closed_on_valid_time_alone(self):
        self.assertFalse(nwp_is_available(origin=B, target=B+4*STEP, valid_time=B+4*STEP,
                         issue_time=None, availability_time=None, evidence_verified=False))

    def test_nwp_rejects_late_publication(self):
        self.assertFalse(nwp_is_available(origin=B, target=B+4*STEP, valid_time=B+4*STEP,
                         issue_time=B-STEP, availability_time=B+STEP, evidence_verified=True))

    def test_nwp_rejects_issue_at_origin_and_accepts_verified_prior_run(self):
        kw = dict(origin=B, target=B+4*STEP, valid_time=B+4*STEP, availability_time=B, evidence_verified=True)
        self.assertFalse(nwp_is_available(issue_time=B, **kw))
        self.assertTrue(nwp_is_available(issue_time=B-STEP, **kw))

    def test_shifted_history_never_reads_origin_or_target(self):
        self.assertEqual(max(rolling_times(B, 96)), B-STEP)
        self.assertEqual(min(rolling_times(B, 96)), B-96*STEP)
        self.assertTrue(all(t < B for t in lag_times(B, (1, 4, 12, 96))))
        with self.assertRaises(ValueError): lag_times(B, (0,))

    def test_finite_sample_quantile_is_order_statistic(self):
        self.assertEqual(conformal_radius(list(range(1, 10)), 0.1), 9)
        self.assertEqual(conformal_radius(list(range(1, 20)), 0.1), 18)
        self.assertEqual(conformal_radius([1, 1, 1, 2], 0.5), 1)

    def test_small_calibration_does_not_clamp_rank_to_max(self):
        self.assertTrue(math.isinf(conformal_radius([1] * 8, 0.1)))
        self.assertEqual(clipped_interval(5, math.inf), (0, 20))

    def test_quantile_endpoints_and_invalid_scores(self):
        self.assertTrue(math.isinf(conformal_radius([1, 2], 0)))
        self.assertEqual(conformal_radius([1, 2], 1), 0)
        for scores in [[], [float('nan')], [-1]]:
            with self.assertRaises(ValueError): conformal_radius(scores, 0.1)

    def test_aci_cannot_learn_three_steps_early(self):
        aci = DelayedACI([1] * 100)
        aci.issue(B, 10)
        aci.observe(B + 3*STEP, {})
        self.assertEqual(aci.alpha, 0.1)
        with self.assertRaises(ValueError): aci.observe(B + 3*STEP, {B + 4*STEP: 20})
        aci.observe(B + 4*STEP, {B + 4*STEP: 20})
        self.assertAlmostEqual(aci.alpha, 0.0955)
        self.assertEqual(len(aci.updates), 1)

    def test_aci_feedback_is_once_and_does_not_change_fixed_pool(self):
        aci = DelayedACI([1] * 100)
        aci.issue(B, 10)
        aci.observe(B + 4*STEP, {B + 4*STEP: 10})
        alpha = aci.alpha
        aci.observe(B + 5*STEP, {B + 4*STEP: 10})
        self.assertEqual(aci.alpha, alpha)
        self.assertEqual(len(aci.scores), 100)

    def test_aci_missing_feedback_skips_and_does_not_reset_at_midnight(self):
        aci = DelayedACI([1] * 100, alpha=0.08)
        aci.issue(B - 4*STEP, 10)
        aci.observe(B, {B: None})
        self.assertEqual(aci.alpha, 0.08)
        aci.issue(B, 10)
        self.assertEqual(aci.updates[0]['status'], 'missing_no_update')

    def test_aci_cannot_issue_into_past_after_observing_newer_target(self):
        aci = DelayedACI([1] * 100)
        aci.issue(B, 10)
        aci.observe(B + 4*STEP, {B + 4*STEP: 20})
        with self.assertRaises(ValueError): aci.issue(B + STEP, 10)

    def test_common_cohort_aligns_identical_rows_and_rejects_duplicates(self):
        self.assertEqual(common_cohort(['a','b','c'], ['c','a'], ['a','c','d']), ['a','c'])
        with self.assertRaises(ValueError): common_cohort(['a','a'], ['a'])

    def test_bootstrap_indices_preserve_pairing_and_consecutive_day_order(self):
        days = [B+timedelta(days=i) for i in range(31)]
        indices = moving_day_blocks(days, 3, 1229674)
        self.assertEqual(len(indices), 31)
        self.assertEqual(indices, moving_day_blocks(days, 3, 1229674))
        for start in range(0, 30, 3):
            self.assertEqual(indices[start:start+3], list(range(indices[start], indices[start]+3)))
        a, b = list(range(31)), [x+2 for x in range(31)]
        self.assertEqual(sum(b[i]-a[i] for i in indices)/len(indices), 2)

    def test_bootstrap_refuses_to_join_nonconsecutive_days(self):
        with self.assertRaises(ValueError): moving_day_blocks([B, B+timedelta(days=2)], 2, 1)

    def test_first_month_nested_layout_includes_warmup_and_both_purges(self):
        start = datetime(2018, 8, 1, tzinfo=TZ)
        self.assertEqual([first_inner_training_count(start, B, h) for h in HORIZONS], [1140,1116,864])
        self.assertTrue(all(first_inner_training_count(start, B, h) >= 7*96 for h in HORIZONS))
        self.assertEqual(first_inner_training_count(start, B, 96, inner_block_days=7), 576)
        self.assertLess(first_inner_training_count(start, B, 96, inner_block_days=7), 7*96)

    def test_final_monthly_selection_cannot_see_november_tail_after_first_december_origin(self):
        december = datetime(2018, 12, 1, tzinfo=TZ)
        for h in HORIZONS:
            cutoff = earliest_origin(december, h)
            self.assertTrue(eligible_final_selection_target(cutoff-STEP, h))
            self.assertFalse(eligible_final_selection_target(cutoff, h))
            self.assertFalse(eligible_final_selection_target(december, h))
            excluded_tail = [december-i*STEP for i in range(1,97)
                             if not eligible_final_selection_target(december-i*STEP, h)]
            self.assertEqual(len(excluded_tail), h)
        self.assertFalse(eligible_final_selection_target(B-STEP, 96))


if __name__ == '__main__':
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TemporalProtocolTests)
    names = [t.id() for t in suite]
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    root = Path(__file__).resolve().parent
    (root/'temporal_test_output_20261012.txt').write_text(stream.getvalue(), encoding='utf-8')
    report = {'date': '2026-10-12', 'tests_run': result.testsRun, 'passed': result.wasSuccessful(),
              'failures': len(result.failures), 'errors': len(result.errors), 'tests': names,
              'scope': 'Synthetic safeguards only; no dataset/model research result; January not read',
              'source_sha256': hashlib.sha256((root/'temporal_rules.py').read_bytes()).hexdigest()}
    (root/'temporal_test_report_20261012.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(stream.getvalue())
    raise SystemExit(not result.wasSuccessful())
