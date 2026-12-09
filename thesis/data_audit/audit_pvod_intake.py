"""Version-pinned PVOD intake. Outcomes outside Aug-Nov 2018 are never parsed.

Only each record's first CSV field is decoded before the development-period gate.
December/January checks are limited to timestamp/schema availability and counts.
The original archive is kept byte-for-byte and checksum-verified on every run.
No imputation, exclusion, model fitting, or held-out value profiling occurs here.
"""
from __future__ import annotations
import csv, hashlib, io, json, math, os, stat
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'thesis/data_audit'
RAW = ROOT / 'thesis/data/raw/PVOD_v1_0_V4/PVODdatasets_v1.0.zip'
OUT = ROOT / 'thesis/data/development'
EXPECTED_SHA256 = '0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e'
EXPECTED_MD5 = '5cb8ebfb4cdc99973deacf1bea8bacc3'
LOCAL_TZ = timezone(timedelta(hours=8), name='Asia/Shanghai')  # No DST in 2018-2019.
START = datetime(2018, 8, 1, tzinfo=LOCAL_TZ)
END = datetime(2018, 12, 1, tzinfo=LOCAL_TZ)
STUDY_END = datetime(2019, 2, 1, tzinfo=LOCAL_TZ)
EXPECTED_FIELDS = ['date_time','nwp_globalirrad','nwp_directirrad','nwp_temperature',
 'nwp_humidity','nwp_windspeed','nwp_winddirection','nwp_pressure','lmd_totalirrad',
 'lmd_diffuseirrad','lmd_temperature','lmd_pressure','lmd_winddirection','lmd_windspeed','power']

def digest(b, alg='sha256'):
    return hashlib.new(alg, b).hexdigest()

def run():
    OUT.mkdir(parents=True, exist_ok=True)
    blob = RAW.read_bytes()
    assert digest(blob) == EXPECTED_SHA256, 'Raw archive identity changed; stop.'
    assert digest(blob, 'md5') == EXPECTED_MD5, 'Official archive MD5 mismatch.'
    structural_months = Counter()
    timestamps = []
    dev = []
    invalid_timestamps = []
    parse_issues = []
    with ZipFile(RAW) as z:
        inventory = [{'name': i.filename, 'bytes': i.file_size, 'crc32': format(i.CRC,'08x')}
                     for i in z.infolist() if not i.is_dir()]
        metadata_bytes = z.read('metadata.csv')
        metadata = list(csv.DictReader(io.StringIO(metadata_bytes.decode('utf-8-sig'), newline='')))
        station = [m for m in metadata if m['Station_ID'] == 'station01']
        assert len(station) == 1
        assert station[0]['Capacity'] == '20000' and station[0]['PV_Technology'] == 'Poly-Si'
        station_hash = hashlib.sha256()
        with z.open('station01.csv') as f:
            header_b = f.readline()
            station_hash.update(header_b)
            fields = next(csv.reader([header_b.decode('utf-8-sig').strip()]))
            assert fields == EXPECTED_FIELDS, 'Unexpected schema; inspect before intake.'
            for line_number, raw_line in enumerate(f, 2):
                station_hash.update(raw_line)
                if not raw_line.strip():
                    continue
                # Do not decode, parse, expose, aggregate or persist non-development outcomes.
                timestamp_only = raw_line.split(b',', 1)[0].decode('ascii').strip()
                try:
                    ts_utc = datetime.strptime(timestamp_only, '%Y-%m-%d %H:%M:%S').replace(tzinfo=timezone.utc)
                    ts_local = ts_utc.astimezone(LOCAL_TZ)
                except ValueError:
                    invalid_timestamps.append({'line':line_number,'timestamp':timestamp_only})
                    continue
                timestamps.append(ts_local)
                structural_months[ts_local.strftime('%Y-%m')] += 1
                if not START <= ts_local < END:
                    continue
                cells = next(csv.reader([raw_line.decode('utf-8-sig').strip()]))
                if len(cells) != len(fields):
                    parse_issues.append({'line':line_number,'column_count':len(cells),'timestamp':timestamp_only})
                    continue
                record = dict(zip(fields, cells))
                record['date_time_utc'] = ts_utc.isoformat()
                record['date_time_local'] = ts_local.isoformat()
                record['_timestamp'] = ts_local
                dev.append(record)
        station_sha256 = station_hash.hexdigest()

    key_counts = Counter(r['_timestamp'] for r in dev)
    duplicate_keys = [t.isoformat() for t, n in key_counts.items() if n > 1]
    assert not duplicate_keys, 'Duplicate development timestamps require explicit resolution; no silent drop.'
    by_time = {r['_timestamp']:r for r in dev}
    grid = []
    stamp = START
    while stamp < END:
        grid.append(stamp)
        stamp += timedelta(minutes=15)
    missing_by_column = Counter()
    non_numeric_by_column = Counter()
    nonfinite_by_column = Counter()
    physical = Counter()
    numeric_values = {col: [] for col in fields[1:]}
    month_checks = {}
    prepared = []
    for stamp in grid:
        month = stamp.strftime('%Y-%m')
        mc = month_checks.setdefault(month, {'expected_rows':0,'source_rows':0,'missing_grid_rows':0,
                                            'invalid_power_rows':0,'negative_power_rows':0,'over_capacity_power_rows':0})
        mc['expected_rows'] += 1
        source = by_time.get(stamp)
        row = {k:'' for k in fields}
        row.update(date_time=stamp.astimezone(timezone.utc).strftime('%Y-%m-%d %H:%M:%S'),
                   date_time_utc=stamp.astimezone(timezone.utc).isoformat(), date_time_local=stamp.isoformat())
        row['source_row_present'] = int(source is not None)
        row['duplicate_timestamp'] = 0
        nums = {}
        if source is not None:
            row.update({k:v for k,v in source.items() if k != '_timestamp'})
            mc['source_rows'] += 1
        else:
            mc['missing_grid_rows'] += 1
        for col in fields[1:]:
            val = row[col]
            if not val or val.lower() in {'nan','na','null','none','n/a'}:
                missing_by_column[col] += 1
                nums[col] = float('nan')
            else:
                try:
                    nums[col] = float(val)
                    if not math.isfinite(nums[col]):nonfinite_by_column[col] += 1
                except ValueError:
                    nums[col] = float('nan')
                    non_numeric_by_column[col] += 1
        p = nums['power']
        for col, val in nums.items():
            if math.isfinite(val):numeric_values[col].append(val)
        valid = math.isfinite(p) and 0 <= p <= 20
        row['power_valid_0_20_mw'] = int(valid)
        row['power_issue'] = ('missing_grid_row' if source is None else 'missing_or_nonfinite' if not math.isfinite(p)
                              else 'below_zero' if p < 0 else 'above_capacity' if p > 20 else '')
        mc['invalid_power_rows'] += int(not valid)
        mc['negative_power_rows'] += int(math.isfinite(p) and p < 0)
        mc['over_capacity_power_rows'] += int(math.isfinite(p) and p > 20)
        physical['negative_power_rows'] += int(math.isfinite(p) and p < 0)
        physical['over_capacity_power_rows'] += int(math.isfinite(p) and p > 20)
        physical['invalid_power_rows'] += int(not valid)
        prepared.append(row)
    out_path = OUT / 'station01_aug_nov2018_grid.csv'
    output_fields = fields + ['date_time_utc','date_time_local','source_row_present','duplicate_timestamp',
                             'power_valid_0_20_mw','power_issue']
    with out_path.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=output_fields);writer.writeheader();writer.writerows(prepared)

    all_counter=Counter(timestamps)
    study_times=[t for t in timestamps if START <= t < STUDY_END]
    development_power=[float(r['power']) for r in prepared if r['power_valid_0_20_mw']]
    result={
        'audit_date':'2026-10-12','scope':'data intake only; no models or tuning',
        'raw_archive':{'path':str(RAW),'bytes':len(blob),'sha256':digest(blob),'md5':digest(blob,'md5'),
                       'matches_official_md5':True,'archive_members':inventory},
        'station01':{'sha256':station_sha256,'native_column_count':len(fields),'fields':fields,
                     'station_metadata':station[0],'metadata_sha256':digest(metadata_bytes),
                     'metadata_replacement_characters':metadata_bytes.decode('utf-8-sig').count('\ufffd'),
                     'capacity_kw':20000,'capacity_mw':20,'power_unit':'MW'},
        'timestamp_only_checks':{
            'all_source_row_count':len(timestamps),'invalid_timestamp_count':len(invalid_timestamps),
            'first_utc':min(timestamps).astimezone(timezone.utc).isoformat(),
            'last_utc':max(timestamps).astimezone(timezone.utc).isoformat(),
            'first_local':min(timestamps).isoformat(),'last_local':max(timestamps).isoformat(),
            'local_month_row_counts':dict(sorted(structural_months.items())),
            'duplicate_timestamp_count':sum(v-1 for v in all_counter.values()),
            'off_15minute_grid_count':sum(t.minute%15!=0 or t.second!=0 for t in timestamps),
            'study_expected_grid_rows':17664,'study_observed_rows':len(study_times),
            'source_time_zone':'UTC','study_time_zone':'Asia/Shanghai','conversion_hours':8},
        'development':{
            'start_inclusive':START.isoformat(),'end_exclusive':END.isoformat(),'expected_grid_rows':len(grid),
            'source_rows':len(dev),'output_rows':len(prepared),'output_columns':output_fields,
            'duplicate_timestamp_keys':duplicate_keys,'malformed_records':parse_issues,
            'missing_grid_rows':sum(r['source_row_present']==0 for r in prepared),
            'missing_values_by_column':{k:missing_by_column[k] for k in fields[1:]},
            'non_numeric_values_by_column':dict(non_numeric_by_column),'nonfinite_values_by_column':dict(nonfinite_by_column),
            'numeric_ranges_development_only':{k:{'min':min(v),'max':max(v)} for k,v in numeric_values.items()},
            'meteorology_domain_flags':{
                'negative_irradiance':sum(v < 0 for k in ['nwp_globalirrad','nwp_directirrad','lmd_totalirrad','lmd_diffuseirrad'] for v in numeric_values[k]),
                'humidity_outside_0_100':sum(not 0<=v<=100 for v in numeric_values['nwp_humidity']),
                'negative_wind_speed':sum(v<0 for k in ['nwp_windspeed','lmd_windspeed'] for v in numeric_values[k]),
                'wind_direction_outside_0_360':sum(not 0<=v<=360 for k in ['nwp_winddirection','lmd_winddirection'] for v in numeric_values[k]),
                'nonpositive_pressure':sum(v<=0 for k in ['nwp_pressure','lmd_pressure'] for v in numeric_values[k])},
            'target_validity':dict(physical),'by_local_month':month_checks,
            'valid_power_min_mw':min(development_power),'valid_power_max_mw':max(development_power),
            'file':str(out_path),'sha256':digest(out_path.read_bytes()),
            'cleaning_applied':'No target clipping or imputation. Raw numeric strings preserved; grid and validity flags added.'},
        'holdout_protection':{
            'december_calibration_outcomes_parsed':False,'january_test_outcomes_parsed':False,
            'january_outcomes_exposed':False,'january_summary_statistics_computed':False,
            'held_out_access':'Only timestamp field read for partitioning; remaining bytes streamed for source hash, never decoded or parsed.'},
        'nwp':{'issue_time_field_present':False,'run_identifier_present':False,'availability_time_field_present':False,
               'native_time_fields':['date_time'],'f4_eligible_for_core':False,
               'decision':'Exclude target-time NWP from core per proposal fallback until issue/run and actual availability can be verified.'},
        'checks_passed':{
            'official_archive_md5':True,'source_sha256':True,'exact_station01_schema':fields==EXPECTED_FIELDS,
            'unique_station01_metadata':len(station)==1,'station_capacity_kw':station[0]['Capacity']=='20000',
            'station_technology':station[0]['PV_Technology']=='Poly-Si','no_duplicate_development_times':not duplicate_keys,
            'development_only_output':all(START<=r['_timestamp']<END for r in dev),
            'no_malformed_development_records':not parse_issues,'source_complete_six_month_grid':len(study_times)==17664,
            'heldout_outcomes_not_parsed':True}}
    (AUDIT/'intake_audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    (AUDIT/'station01_metadata.json').write_text(json.dumps(station[0],indent=2),encoding='utf-8')
    os.chmod(RAW,stat.S_IREAD)
    print(json.dumps({'development_rows':len(prepared),'source_rows':len(timestamps),'study_rows':len(study_times),
                     'months':dict(sorted(structural_months.items())),'target_validity':dict(physical),
                     'missing':dict(missing_by_column),'output':str(out_path),'all_checks_pass':all(result['checks_passed'].values())},indent=2))

if __name__=='__main__':run()
