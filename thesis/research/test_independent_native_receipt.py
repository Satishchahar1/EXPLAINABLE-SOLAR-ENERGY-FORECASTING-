"""Adversarial validation of the bounded native-forecast evidence receipt.

Fixtures contain synthetic forecasts; these tests do not run SARIMA or prove
real model accuracy. They check that repeated targets, omitted parameter hashes
and an incomplete history cannot pass the independent evidence audit.
"""
import json

import pandas as pd
import pytest

import independent_review as review


@pytest.fixture
def receipt(tmp_path,monkeypatch):
    monkeypatch.setattr(review,'ROOT',tmp_path)
    directory=tmp_path/'evidence/sarima'
    (directory/'fit_cache').mkdir(parents=True)
    data=tmp_path/'data/development/station01_aug_nov2018_grid.csv'
    data.parent.mkdir(parents=True);data.write_text('synthetic fixture only')
    script=tmp_path/'research/check_saved_sarima_forecasts.py'
    script.parent.mkdir(parents=True);script.write_text('# synthetic source identity')
    aggregate=directory/'honest_completed.json';aggregate.write_text('{}')
    artifacts={str(aggregate.relative_to(tmp_path)):review.digest(aggregate)}
    checks=[]
    for h in (4,12,96):
        csv_rows=[]
        for month in (9,10,11):
            fold=f'honest_h{h}_2018{month:02d}'
            fit=directory/'fit_cache'/f'{fold}.json';fit.write_text('{}')
            artifacts[str(fit.relative_to(tmp_path))]=review.digest(fit)
            for day in (1,15,28):
                target=review.timestamp(f'2018-{month:02d}-{day:02d}')
                origin=target-h*review.STEP
                raw=float(day+month/10)
                csv_rows.append({'target_time':target.isoformat(),'origin_time':origin.isoformat(),
                                 'fold':fold,'raw':raw,'fit_cache_key':fold})
                checks.append({'horizon':h,'fold':fold,'target_time':target.isoformat(),
                    'origin_time':origin.isoformat(),'max_history_time':origin.isoformat(),
                    'history_rows':int((origin-review.timestamp('2018-08-01'))/review.STEP)+1,
                    'frozen_fit_cache_key':fold,'native_get_forecast_raw_mw':raw,
                    'saved_batch_raw_mw':raw,'absolute_error_mw':0.,'passed':True})
        csv=directory/f'h{h}_honest_oof.csv';pd.DataFrame(csv_rows).to_csv(csv,index=False)
        manifest=directory/f'h{h}_honest_manifest.json';manifest.write_text('{}')
        for path in (csv,manifest):artifacts[str(path.relative_to(tmp_path))]=review.digest(path)
    report={'status':'passed','expected_checks':27,'checks':checks,'source_sha256':review.digest(script),
            'development_sha256':review.digest(data),'estimator_refits':0,'holdout_values_parsed':False,
            'atol_mw':1e-9,'rtol':1e-10,'max_absolute_error_mw':0.,'artifact_hashes':artifacts}
    path=directory/'native_forecast_reproduction_20261013.json'
    def save():path.write_text(json.dumps(report),encoding='utf-8')
    save()
    return directory,report,save


def test_accepts_exact_bound_sample_without_refitting(receipt):
    directory,_,_=receipt
    audit=review.Audit();audit.native_forecast_reproduction(directory)
    assert audit.sections['sarima_native_reproduction']['checks']==27
    assert all(check['passed'] for check in audit.checks)


def test_rejects_repeating_a_passed_target_to_fill_27_rows(receipt):
    directory,report,save=receipt
    report['checks'][-1]=report['checks'][0].copy();save()
    with pytest.raises(AssertionError,match='unique planned'):
        review.Audit().native_forecast_reproduction(directory)


def test_rejects_omitted_parameter_hash_even_if_all_predictions_match(receipt):
    directory,report,save=receipt
    key=next(key for key in report['artifact_hashes'] if 'fit_cache' in key)
    del report['artifact_hashes'][key];save()
    with pytest.raises(AssertionError,match='binds every'):
        review.Audit().native_forecast_reproduction(directory)


def test_rejects_incomplete_prefix_even_with_correct_endpoint(receipt):
    directory,report,save=receipt
    report['checks'][0]['history_rows']-=1;save()
    with pytest.raises(AssertionError,match='complete causal prefix'):
        review.Audit().native_forecast_reproduction(directory)
