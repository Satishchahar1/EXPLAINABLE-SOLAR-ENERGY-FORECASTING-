"""Synthetic checks of causal state-space projection and strict data boundaries."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sarima_runner as sr
import numpy as np
import pandas as pd


def stable_parameters(model):
    return np.array([1.0 if name=='sigma2' else .15 for name in model.param_names])


def sequential_reference(values,candidate,params,origins,horizon):
    """Slow public statsmodels API: filter prefix, append each new observation."""
    first=int(min(origins))
    result=sr.make_model(values[:first+1],candidate).filter(params,cov_type='none')
    forecasts={first:float(result.get_forecast(horizon).predicted_mean[-1])}
    for origin in range(first+1,int(max(origins))+1):
        result=result.extend(np.array([values[origin]]))
        if origin in origins:
            forecasts[origin]=float(result.get_forecast(horizon).predicted_mean[-1])
    return np.array([forecasts[int(origin)] for origin in origins])


class CausalSarimaTests(unittest.TestCase):
    def test_all_eight_structures_match_slow_sequential_with_missing_observations(self):
        rng=np.random.default_rng(91)
        values=np.sin(np.arange(90)/5)+rng.normal(0,.25,90)
        values[[13,27,43,57]]=np.nan
        origins=np.array([40,44,49,58])
        candidates=sr.read_frozen_protocol()['sarima_candidates']
        with sr.model_slot('SARIMA synthetic state validation'):
            for order,seasonal in candidates:
                # Short seasonal period exercises identical state-space algebra.
                candidate=[order,[*seasonal[:3],7]]
                params=stable_parameters(sr.make_model(values,candidate))
                for horizon in (4,12,96):
                    with self.subTest(order=order,seasonal=seasonal,horizon=horizon):
                        actual=sr.batch_causal_means(values,candidate,params,origins,horizon)
                        expected=sequential_reference(values,candidate,params,origins,horizon)
                        np.testing.assert_allclose(actual,expected,rtol=1e-9,atol=1e-9)

    def test_actual_96_step_season_and_differencing_match_reference(self):
        values=np.sin(np.arange(250)*2*np.pi/96)+np.arange(250)*.001
        values[201]=np.nan
        origins=np.array([199,202,205])
        candidates=sr.read_frozen_protocol()['sarima_candidates']
        with sr.model_slot('SARIMA actual season synthetic validation'):
            for idx in (0,5,6):
                candidate=candidates[idx]
                params=stable_parameters(sr.make_model(values,candidate))
                for horizon in (4,12,96):
                    with self.subTest(candidate=idx,horizon=horizon):
                        got=sr.batch_causal_means(values,candidate,params,origins,horizon)
                        expected=sequential_reference(values,candidate,params,origins,horizon)
                        np.testing.assert_allclose(got,expected,rtol=1e-8,atol=1e-8)

    def test_future_perturbation_cannot_change_earlier_forecast(self):
        candidate=[[1,0,1],[0,1,1,7]]
        values=np.cos(np.arange(90)/3)
        params=stable_parameters(sr.make_model(values,candidate))
        changed=values.copy();changed[46:]=1e9
        with sr.model_slot('SARIMA future perturbation synthetic check'):
            earlier=sr.batch_causal_means(values,candidate,params,[45,69],12)[0]
            mutated=sr.batch_causal_means(changed,candidate,params,[45,69],12)[0]
            truncated=sr.batch_causal_means(values[:46],candidate,params,[45],12)[0]
        self.assertAlmostEqual(earlier,mutated,places=12)
        self.assertAlmostEqual(earlier,truncated,places=12)

    def test_unknown_input_rejected_before_pandas_parses(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'untrusted.csv'
            path.write_text('date_time_local,power\n2019-01-01T00:00:00+08:00,999999\n')
            with patch.object(sr.pd,'read_csv',side_effect=AssertionError('Must not parse')):
                with self.assertRaisesRegex(ValueError,'Input hash'):
                    sr.read_development(path)

    def test_fit_and_prediction_refuse_calibration_and_test_boundaries(self):
        data=pd.Series([1.],index=[pd.Timestamp('2018-08-01',tz=sr.ZONE)])
        with self.assertRaisesRegex(ValueError,'beyond development'):
            sr.fit_candidate(data,sr.DEV_END+sr.DELTA,[[1,0,0],[1,0,0,96]],0,'a','b')
        with self.assertRaisesRegex(ValueError,'December/January'):
            sr.predict_block(data,sr.DEV_END,sr.DEV_END+sr.DELTA,4,
                             {'status':'converged'},sr.DEV_END-sr.DELTA)

    def test_inner_blocks_and_fit_labels_strictly_precede_outer_origin(self):
        p=sr.read_frozen_protocol()
        for horizon in (4,12,96):
            outer=pd.Timestamp('2018-09-01',tz=sr.ZONE)
            cutoff=outer-horizon*sr.DELTA
            blocks=sr.inner_blocks(outer,horizon,p)
            self.assertEqual(blocks[-1][1],cutoff)
            self.assertEqual(blocks[0][0],cutoff-pd.Timedelta(days=18))
            for start,end in blocks:
                self.assertEqual(end-start,pd.Timedelta(days=6))
                first_origin=start-horizon*sr.DELTA
                with self.assertRaises(ValueError):
                    sr.assert_oof_provenance(first_origin,start,horizon,first_origin,first_origin-sr.DELTA)

    def test_cache_signature_includes_actual_implementation_hashes(self):
        data=pd.Series([1.],index=[pd.Timestamp('2018-08-01',tz=sr.ZONE)])
        one=sr.fit_signature(data,sr.DEV_END,[[1,0,0],[1,0,0,96]],'protocol','data')
        self.assertIn('research/sarima_runner.py', {k.replace('\\','/') for k in one['implementation_sha256']})
        with patch.object(sr,'implementation_hashes',return_value={'changed':'hash'}):
            changed=sr.fit_signature(data,sr.DEV_END,[[1,0,0],[1,0,0,96]],'protocol','data')
        self.assertNotEqual(one,changed)

    def test_subset_manifest_never_claims_all_horizons_complete(self):
        identity={'test':'synthetic'}
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            def save_horizon(h):
                targets=pd.date_range('2018-09-01','2018-12-01',freq='15min',inclusive='left',tz=sr.ZONE)
                frame=pd.DataFrame({'target_time':targets,'fold':[f'honest_h{h}_{t:%Y%m}' for t in targets]})
                path=output/f'h{h}_honest_oof.csv';sr.save_csv(path,frame)
                sr.atomic_json(output/f'h{h}_honest_manifest.json',{'identity':identity,'horizon':h,
                    'prediction_sha256':sr.sha(path),'results':[{'month':m} for m in (9,10,11)]})
            save_horizon(4);sr.update_honest_aggregate(output,identity)
            report=json.loads((output/'honest_completed.json').read_text())
            self.assertFalse(report['complete']);self.assertEqual(report['missing_horizons'],[12,96])
            save_horizon(12);save_horizon(96);sr.update_honest_aggregate(output,identity)
            report=json.loads((output/'honest_completed.json').read_text())
            self.assertTrue(report['complete']);self.assertEqual(report['fold_count'],9)
            self.assertEqual(len(pd.read_csv(output/'honest_oof_predictions.csv')),26208)
            (output/'h4_honest_oof.csv').write_text('altered')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):sr.update_honest_aggregate(output,identity)

    def test_parallel_process_bound_and_development_fit_grid(self):
        with self.assertRaisesRegex(ValueError,'eight SARIMA'):
            sr.precompute_fits(None,None,(), 'honest',sr.OUT,workers=9)
        p=sr.read_frozen_protocol()
        series=pd.Series([0.],index=[pd.Timestamp('2018-08-01',tz=sr.ZONE)])
        with tempfile.TemporaryDirectory() as folder:
            jobs=sr.planned_fit_jobs(series,p,(4,12,96),'honest',Path(folder))
        self.assertEqual(len(jobs),288)
        self.assertEqual(len({(j[0],j[2]) for j in jobs}),288)
        self.assertTrue(all(pd.Timestamp(j[0])<sr.DEV_END for j in jobs))
        self.assertEqual(min(pd.Timestamp(j[0]) for j in jobs),pd.Timestamp('2018-08-12',tz=sr.ZONE))
        self.assertGreater(sr.process_rss_mb(sr.os.getpid()),0)


if __name__=='__main__':
    unittest.main(verbosity=2)
