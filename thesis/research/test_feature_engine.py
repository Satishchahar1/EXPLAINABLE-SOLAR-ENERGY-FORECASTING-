"""Causal feature regression tests; source tests read only the pinned development CSV."""
from hashlib import sha256
import io
import json
from pathlib import Path
import statistics
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pvlib
import feature_engine as fe


def synthetic_frame(days=5):
    idx=pd.date_range(fe.START,periods=days*96,freq=fe.STEP,name='observation_time')
    values=np.arange(len(idx),dtype=float)
    frame=pd.DataFrame({'power':values/1000,
        'lmd_totalirrad':100+values,'lmd_diffuseirrad':50+values/2,
        'lmd_temperature':20+values/100,'lmd_pressure':np.full(len(idx),1010.),
        'lmd_winddirection':values%360,'lmd_windspeed':1+values/1000},index=idx)
    frame.attrs={'source':'synthetic test fixture'}
    return frame


class FeatureEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=synthetic_frame()
        cls.tables={h:fe._build_from_frame(cls.raw,h) for h in fe.HORIZONS}

    def test_exact_group_counts_and_nesting(self):
        self.assertEqual({g:len(c) for g,c in fe.feature_groups.items()},{'F1':7,'F2':21,'F3':63})
        self.assertEqual(fe.feature_groups['F2'][:7],fe.feature_groups['F1'])
        self.assertEqual(fe.feature_groups['F3'][:21],fe.feature_groups['F2'])
        self.assertEqual(len(set(fe.feature_groups['F3'])),63)

    def test_no_target_nwp_identifiers_or_diagnostics_in_predictors(self):
        self.assertFalse(any('nwp' in c for c in fe.feature_groups['F3']))
        self.assertFalse(set(fe.DIAGNOSTIC_COLUMNS)&set(fe.feature_groups['F3']))
        self.assertFalse(any('lag_0' in c for c in fe.feature_groups['F3']))

    def test_future_perturbation_changes_target_but_not_forecast_features(self):
        t=self.raw.index[300]
        changed=self.raw.copy()
        future=changed.index>t
        changed.loc[future,'power']=17.
        for c in fe.LMD_COLUMNS:changed.loc[future,c]=123.
        for h in fe.HORIZONS:
            u=t+h*fe.STEP
            old=self.tables[h].loc[u]
            new=fe._build_from_frame(changed,h).loc[u]
            np.testing.assert_array_equal(old[fe.feature_groups['F3']].astype(float),new[fe.feature_groups['F3']].astype(float))
            self.assertNotEqual(old['y'],new['y'])

    def test_origin_measurement_not_a_tree_feature_but_changes_persistence(self):
        t=self.raw.index[300];u=t+4*fe.STEP
        changed=self.raw.copy();changed.loc[t,'power']=19.
        for c in fe.LMD_COLUMNS:changed.loc[t,c]=122.
        old=self.tables[4].loc[u];new=fe._build_from_frame(changed,4).loc[u]
        np.testing.assert_array_equal(old[fe.feature_groups['F3']].astype(float),new[fe.feature_groups['F3']].astype(float))
        self.assertNotEqual(old['persistence'],new['persistence'])

    def test_recent_available_history_changes_expected_lag(self):
        t=self.raw.index[300];u=t+4*fe.STEP
        changed=self.raw.copy();changed.loc[t-fe.STEP,'power']=19.
        row=fe._build_from_frame(changed,4).loc[u]
        self.assertEqual(row['power_lag_1'],19.)
        self.assertEqual(row['power_lag_2'],self.raw.loc[t-2*fe.STEP,'power'])

    def test_shifted_rolling_mean_and_sample_standard_deviation(self):
        t=self.raw.index[300]
        for h in fe.HORIZONS:
            row=self.tables[h].loc[t+h*fe.STEP]
            for w in fe.POWER_WINDOWS:
                values=[self.raw.loc[t-i*fe.STEP,'power'] for i in range(w,0,-1)]
                self.assertAlmostEqual(row[f'power_roll_mean_{w}'],statistics.mean(values),places=12)
                self.assertAlmostEqual(row[f'power_roll_std_{w}'],statistics.stdev(values),places=11)

    def test_wind_direction_wrap_uses_vector_components(self):
        changed=self.raw.copy();t=changed.index[300]
        for i,angle in zip((4,3,2,1),(359.,1.,359.,1.)):
            changed.loc[t-i*fe.STEP,'lmd_winddirection']=angle
        row=fe._build_from_frame(changed,4).loc[t+4*fe.STEP]
        s=row['lmd_winddirection_sin_roll_mean_4'];c=row['lmd_winddirection_cos_roll_mean_4']
        self.assertAlmostEqual(s,0.,places=12)
        self.assertGreater(c,0.999)
        self.assertLess(abs(np.degrees(np.arctan2(s,c))),1e-8)

    def test_features_are_target_geometry_not_origin_geometry(self):
        u=pd.Timestamp('2018-08-04 12:00',tz=fe.TIMEZONE)
        expected=pvlib.solarposition.get_solarposition(pd.DatetimeIndex([u]),latitude=38.18306,
            longitude=117.45722,altitude=0.,pressure=101325.,temperature=12.,method='nrel_numpy')
        for h in fe.HORIZONS:
            row=self.tables[h].loc[u]
            self.assertAlmostEqual(row['time_of_day_sin'],0.,places=12)
            self.assertAlmostEqual(row['time_of_day_cos'],-1.,places=12)
            self.assertAlmostEqual(row['solar_elevation_geometric'],expected['elevation'].iloc[0],places=10)
            self.assertEqual(row['origin_time'],u-h*fe.STEP)
        np.testing.assert_array_equal(self.tables[4].loc[u,fe.feature_groups['F1']].astype(float),
                                      self.tables[96].loc[u,fe.feature_groups['F1']].astype(float))

    def test_initial_exclusions_include_full_lag_history_and_horizon(self):
        for h in fe.HORIZONS:
            frame=self.tables[h]
            self.assertEqual(len(frame),len(self.raw)-(96+h))
            self.assertEqual(frame.index.min(),fe.START+(96+h)*fe.STEP)
            self.assertEqual(frame.index.name,'target_index')

    def test_naive_equations_and_h96_identity(self):
        t=self.raw.index[300]
        for h in fe.HORIZONS:
            u=t+h*fe.STEP;row=self.tables[h].loc[u]
            self.assertEqual(row['persistence'],self.raw.loc[t,'power'])
            self.assertEqual(row['seasonal_naive'],self.raw.loc[u-96*fe.STEP,'power'])
        np.testing.assert_array_equal(self.tables[96]['persistence'],self.tables[96]['seasonal_naive'])

    def test_isolated_history_gap_not_imputed(self):
        changed=self.raw.copy();t=changed.index[300]
        changed.loc[t-fe.STEP,'power']=np.nan
        full=fe._build_from_frame(changed,4,return_all=True)
        u=t+4*fe.STEP
        self.assertTrue(pd.isna(full.loc[u,'power_roll_mean_4']))
        self.assertFalse(full.loc[u,'eligible_common'])
        self.assertNotIn(u,fe._build_from_frame(changed,4).index)

    def test_target_missing_or_invalid_is_not_repaired_or_clipped(self):
        for value in (np.nan,-1.,21.):
            changed=self.raw.copy();u=changed.index[300];changed.loc[u,'power']=value
            self.assertNotIn(u,fe._build_from_frame(changed,4).index)

    def test_weather_missingness_removes_common_rows_in_all_groups(self):
        changed=self.raw.copy();t=changed.index[300];changed.loc[t-fe.STEP,'lmd_temperature']=np.nan
        common=fe._build_from_frame(changed,4)
        self.assertNotIn(t+4*fe.STEP,common.index)

    def test_forbid_december_and_irregular_or_duplicate_grid(self):
        cases=[self.raw.drop(index=self.raw.index[10]),pd.concat([self.raw,self.raw.iloc[[-1]]])]
        late=self.raw.copy();late.index=pd.date_range('2018-12-01',periods=len(late),freq=fe.STEP,tz=fe.TIMEZONE)
        cases.append(late)
        for frame in cases:
            with self.assertRaises(ValueError):fe._build_from_frame(frame,4)

    def test_forbid_naive_wrong_timezone_and_wrong_horizon(self):
        for idx in (self.raw.index.tz_localize(None),self.raw.index.tz_convert('UTC')):
            changed=self.raw.copy();changed.index=idx
            with self.assertRaises(ValueError):fe._build_from_frame(changed,4)
        with self.assertRaises(ValueError):fe._build_from_frame(self.raw,5)

    def test_source_sha_guard_runs_before_csv_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake=Path(tmp)/'changed.csv';fake.write_text('power\n1\n',encoding='utf-8')
            with patch.object(fe,'SOURCE_PATH',fake),patch.object(fe.pd,'read_csv') as parser:
                with self.assertRaisesRegex(ValueError,'Untrusted changed file'):fe.load_development()
                parser.assert_not_called()

    def test_protocol_hash_guard_runs_before_csv_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake=Path(tmp)/'changed.json';fake.write_text('{}',encoding='utf-8')
            with patch.object(fe,'PROTOCOL_PATH',fake),patch.object(fe.pd,'read_csv') as parser:
                with self.assertRaisesRegex(ValueError,'Untrusted changed file'):fe.load_development()
                parser.assert_not_called()

    def test_audited_real_development_only_read_and_cohort_counts(self):
        raw=fe.load_development()
        self.assertEqual(len(raw),11712)
        self.assertFalse(any('nwp' in c for c in raw.columns))
        self.assertEqual(str(raw.index.tz),fe.TIMEZONE)
        expected={4:11612,12:11604,96:11520}
        first_inner={4:1140,12:1116,96:864}
        for h in fe.HORIZONS:
            frame=fe._build_from_frame(raw,h)
            self.assertEqual(len(frame),expected[h])
            report=fe.cohort_report(frame,h)
            self.assertEqual(report['stages'][0]['inner'][0]['train']['rows'],first_inner[h])
            for stage in report['stages'][:3]:
                self.assertTrue(stage['all_train_labels_before_first_validation_origin'])
                for inner in stage['inner']:
                    self.assertTrue(inner['seven_full_train_days_met'])
                    self.assertTrue(inner['three_full_validation_days_met'])
                    self.assertTrue(inner['all_train_labels_before_first_validation_origin'])
            final=report['stages'][-1]['final_monthly_selection_folds']
            self.assertEqual(final[-1]['validation']['rows'],2880-h)
            self.assertTrue(all(x['selection_labels_all_before_final_origin'] for x in final))


if __name__=='__main__':
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(FeatureEngineTests)
    names=[t.id() for t in suite]
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    fe.OUTPUT.mkdir(parents=True,exist_ok=True)
    (fe.OUTPUT/'feature_test_output.txt').write_text(stream.getvalue(),encoding='utf-8')
    (fe.OUTPUT/'feature_test_report.json').write_text(json.dumps({'tests_run':result.testsRun,
        'passed':result.wasSuccessful(),'failures':len(result.failures),'errors':len(result.errors),
        'tests':names,'source_sha256':fe.SOURCE_SHA256,'protocol_sha256':fe.PROTOCOL_SHA256,
        'engine_sha256':sha256(Path(fe.__file__).read_bytes()).hexdigest(),
        'evidence_scope':'Synthetic causality checks plus audited real development cohort counts; no forecast results.',
        'december_outcomes_read':False,'january_outcomes_read':False},indent=2)+'\n',encoding='utf-8')
    print(stream.getvalue())
    raise SystemExit(not result.wasSuccessful())
