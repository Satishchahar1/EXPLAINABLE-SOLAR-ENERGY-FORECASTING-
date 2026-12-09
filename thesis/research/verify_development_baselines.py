"""Independent standard-library recomputation of the saved development results."""
from pathlib import Path
from datetime import datetime, timedelta
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'data/development/station01_aug_nov2018_grid.csv'
OUT = ROOT/'evidence/development_baselines'

def main():
    with SOURCE.open(encoding='utf-8-sig',newline='') as handle:
        observed = {datetime.fromisoformat(r['date_time_local']):float(r['power']) for r in csv.DictReader(handle)}
    assert len(observed)==11712
    assert all(t.year==2018 and 8<=t.month<=11 for t in observed)
    report=json.loads((OUT/'metrics.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==report['input_sha256']
    checked=0
    errors={}
    with (OUT/'predictions.csv').open(encoding='utf-8-sig',newline='') as handle:
        for row in csv.DictReader(handle):
            target=datetime.fromisoformat(row['target_time'])
            origin=datetime.fromisoformat(row['origin_time'])
            seasonal=datetime.fromisoformat(row['seasonal_source_time'])
            h=int(row['horizon_steps'])
            assert target-origin==timedelta(minutes=15*h)
            assert target-seasonal==timedelta(days=1)
            assert seasonal<=origin<target
            assert target.year==2018 and 9<=target.month<=11
            assert row['eligible']=='True'
            assert math.isclose(float(row['actual_mw']),observed[target],rel_tol=1e-12,abs_tol=1e-12)
            for model, timestamp in [('persistence',origin),('seasonal_naive',seasonal)]:
                assert math.isclose(float(row[model+'_mw']),observed[timestamp],rel_tol=1e-12,abs_tol=1e-12)
                key=(target.strftime('%Y-%m'),h,model)
                errors.setdefault(key,[]).append(observed[timestamp]-observed[target])
            checked+=1
    assert checked==8736*3
    for item in report['metrics']:
        e=errors[(item['target_month'],item['horizon_steps'],item['model'])]
        mae=math.fsum(abs(x) for x in e)/len(e)
        rmse=math.sqrt(math.fsum(x*x for x in e)/len(e))
        bias=math.fsum(e)/len(e)
        assert len(e)==item['eligible_common_rows']
        for actual,expected in [(mae,item['mae_mw']),(rmse,item['rmse_mw']),(bias,item['mbe_predicted_minus_actual_mw']),(mae/20*100,item['nmae_percent_capacity'])]:
            assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12)
    proof={'status':'Ready within reviewed scope','scope':'Preliminary all-hours development-only naive benchmarks','prediction_rows_recomputed':checked,'metric_records_recomputed':len(report['metrics']),'independent_method':'Python csv/datetime/math source lookups; production pandas helpers not imported','all_values_match':True,'absolute_and_relative_numeric_tolerance':1e-12,'calibration_or_test_values_read':False,'caveats':['Zero telemetry delay is an explicit simulation assumption','Cohort is common to the two naive benchmarks only, not yet the final feature/model comparison','No uncertainty intervals or final-test inference']}
    (OUT/'independent_verification.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    lines=['PRELIMINARY DEVELOPMENT BASELINES 12 OCTOBER 2026','','Ready within reviewed scope. Native power is MW; installed capacity is 20 MW. Predictions use the approved direct horizons and exact timestamps. The input contains only August-November. The evaluation targets are September-November, 8,736 rows per horizon. All 26,208 forecast records and 18 metric records were independently recomputed from the input. December and January outcome values were not read.','','Timing assumption: y_t is available immediately at origin t. This is a simulation convention, not evidence of actual telemetry arrival. These two benchmarks share valid rows; full-model common cohorts and daylight/ramp analysis are still pending.','','Target month | Horizon | Model | N | MAE MW | RMSE MW | nMAE percent capacity']
    for item in report['metrics']:
        lines.append(f"{item['target_month']} | {item['horizon_steps']/4:g} h | {item['model']} | {item['eligible_common_rows']} | {item['mae_mw']:.6f} | {item['rmse_mw']:.6f} | {item['nmae_percent_capacity']:.6f}")
    lines.extend(['','The two 24-hour forecasts are identical by definition: persistence uses y_t and seasonal naive uses y_(t+96-96), which is also y_t. They do not constitute independent 24-hour competitors. The saved metrics are initial development evidence, not final thesis findings or evidence that stacking improves accuracy.'])
    (OUT/'Development_Baseline_Readout_20261012.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(proof,indent=2))

if __name__=='__main__':
    main()
