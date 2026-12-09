"""Create the bounded source record and readiness note from the intake results."""
import csv, hashlib, json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
audit=json.loads((HERE/'intake_audit.json').read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
file_url='https://www.scidb.cn/en/file?fid=6197068d00eb5848da3afc08&mode=front'
dataset_url='https://www.scidb.cn/en/detail?dataSetId=f8f3d7af144f441795c5781497e56b62'
paper_url='https://www.researchgate.net/publication/355389908_A_photovoltaic_power_output_dataset_Multi-source_photovoltaic_power_output_dataset_with_Python_toolkit'
manifest={
 'created':'2026-10-12','status':'official_version4_acquired_development_intake_validated',
 'controlling_proposal':{'path':str(ROOT/'LJMU_Research_Proposal.docx'),'sha256':sha(ROOT/'LJMU_Research_Proposal.docx'),
                         'expected_sha256':'d747bdf1a8f1ac1225ef810bb323dd4e842f184eae8e6d8cc1828a029c042d68'},
 'dataset':{'name':'PVOD v1.0','required_version':4,'selected_version':4,'station_id':'station01',
            'doi':'10.11922/sciencedb.01094','doi_url':'https://doi.org/10.11922/sciencedb.01094',
            'landing_url':dataset_url,'file_url':file_url,
            'file_cstr':'31253.11.sciencedb.01094.005F27D8',
            'file_upload_date':'2021-11-19','version4_publication_date':'2021-11-26',
            'current_default_version':5,'current_default_version_updated':'2026-04-13',
            'selected_by':'Version 4 Visit control in official ScienceDB version history',
            'inbound_transfer':'Official browser Download control; copied unchanged from Downloads/PVODdatasets_v1.0.zip',
            'direct_download_url':'Not exposed by download control; official immutable file-detail identifier retained.',
            'archive':audit['raw_archive'],
            'raw_preservation':'Archive read-only filesystem flag plus required MD5/SHA256 verification; no archive edits.',
            'license':'CC BY 4.0 displayed on exact V4 file page',
            'license_evidence':'sciencedb_v4_file_page.txt and sciencedb_v4_file_identity.png'},
 'related_primary_sources':[
  {'id':'PAPER','doi':'10.1016/j.solener.2021.09.050','publisher_url':'https://www.sciencedirect.com/science/article/pii/S0038092X21008070',
   'readable_author_copy_url':paper_url,'authority':'Original dataset article; author copy linked from author repository',
   'evidence_sections':'Section 2; Table 1; toolkit station-count output',
   'facts':'Native timestamps UTC; Capacity kW, power MW; daily ARW3.9.1 using 12UTC ECMWF input, extracted forecast horizons28–54h. These do not identify the row-specific issue/receipt time.'},
  {'id':'AUTHORS_REPOSITORY','url':'https://github.com/yaotc/PVODataset','captured_tree_sha':'c74e41cf0d9a79b14e3c5a7842cf6b3a22a8a857',
   'local_evidence':['github_tree.json','README.md','LICENSE','src_pvodataset.py','src_utils.py'],
   'license':'Repository MIT; README additionally requests scientific-research use and article citation',
   'scope':'Toolkit; does not contain native station01.csv, refers users to publisher dataset',
   'usage':'Inspected as evidence only; toolkit code was not executed, and its QC filters were not applied.'},
  {'id':'CURRENT_SCIDB_DESCRIPTION','url':dataset_url,'version':5,
   'fact':'Current metadata explicitly states timestamps UTC; corroborates original article/toolkit. V5 was not substituted for V4.'}],
 'nwp_admissibility':audit['nwp'],
 'study_period_reconciliation':{
  'approved_dates_retained':['2018-08-01','2019-01-31'],
  'source_first_local':'2018-07-01T00:00:00+08:00','july_complete_rows':2976,
  'finding':'August-January is the prespecified six-month window, not the earliest six complete available local months.',
  'proposal_edited':False,'suggested_thesis_factual_wording':'Prespecified six-month study period: August 2018 to January 2019.'},
 'outcome_access_boundary':audit['holdout_protection'],
 'artifacts':{}
}
for name in ['audit_pvod_intake.py','intake_audit.json','station01_metadata.json','sciencedb_v4_file_page.txt',
             'sciencedb_v4_selection.txt','sciencedb_v4_file_proof.png','sciencedb_v4_file_identity.png',
             'github_tree.json','README.md','LICENSE','src_pvodataset.py','src_utils.py']:
 p=HERE/name
 manifest['artifacts'][name]={'sha256':sha(p),'bytes':p.stat().st_size}
manifest['development_output']={'path':audit['development']['file'],'sha256':audit['development']['sha256'],
                                'rows':11712,'columns':audit['development']['output_columns']}
assert manifest['controlling_proposal']['sha256']==manifest['controlling_proposal']['expected_sha256']
(HERE/'source_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

units={'date_time':'UTC timestamp','nwp_globalirrad':'W/m2','nwp_directirrad':'W/m2','nwp_temperature':'degrees C',
       'nwp_humidity':'percent','nwp_windspeed':'m/s','nwp_winddirection':'degrees, north clockwise',
       'nwp_pressure':'hPa','lmd_totalirrad':'W/m2','lmd_diffuseirrad':'W/m2','lmd_temperature':'degrees C',
       'lmd_pressure':'hPa','lmd_winddirection':'degrees','lmd_windspeed':'m/s','power':'MW'}
with (HERE/'data_dictionary.csv').open('w',encoding='utf-8',newline='') as f:
 w=csv.writer(f);w.writerow(['field','unit','source','admissibility'])
 for field,unit in units.items():
  rule=('Timestamp alignment only' if field=='date_time' else 'F4 excluded until forecast issue/availability mapping verified'
        if field.startswith('nwp_') else 'Outcome at target; predictor only at or before origin' if field=='power'
        else 'Historical only at or before origin; operational latency assumption must be recorded')
  w.writerow([field,unit,'Original article Table 1; native Version4 header',rule])

review=f'''PVOD STATION01 DATA READINESS REVIEW — 12 OCTOBER 2026

Outcome
The exact proposal dataset, PVOD v1.0 Version 4, was acquired from ScienceDB.
The native Station01 archive identity and development-period intake passed 11
checks. The August-November development grid is ready for protocol-controlled
work. No model was fitted by this audit. Calibration and final-test outcomes
were not decoded or parsed.

Authority and immutable source record
Dataset DOI: https://doi.org/10.11922/sciencedb.01094
Exact V4 file: {file_url}
File identity: PVODdatasets_v1.0.zip; published 26 November 2021.
Downloaded bytes: 7,983,824 (site display 7.61 MB).
Official MD5: 5cb8ebfb4cdc99973deacf1bea8bacc3 — MATCH.
SHA256: 0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e
Raw location: thesis/data/raw/PVOD_v1_0_V4/PVODdatasets_v1.0.zip
The archive has a read-only filesystem flag. The intake refuses a changed hash.
Twenty-one files are in the archive: metadata, ten station CSVs and ten McClear
supporting files. Only Station01 data and station metadata were used.

The DOI currently defaults to Version 5, updated 13 April 2026. Version 4 was
selected using the official history control; Version 5 was not substituted.
The exact V4 file page displays CC BY 4.0. The authors' GitHub toolkit is MIT
and its current README requests scientific-research use and article citation.
Retain attribution to both original article and dataset. No redistribution or
commercial-use decision was made in this audit.

Confirmed station and time definitions
Station01 is Poly-Si, Capacity=20,000 kW=20 MW; coordinates 117.45722 E,
38.18306 N. Native power values are MW (article Table1), so power is NOT divided
by 1000. Native timestamps are UTC; the intake adds eight hours to create
Asia/Shanghai times. No daylight-saving transitions apply in this study period.
Native station schema: one date_time column, seven NWP columns, six local-weather
columns and power: 15 columns in total. See data_dictionary.csv.

Timestamp-only checks over the archive
Station01 contains 33,408 observations, matching the proposal's cited count.
The approved August-January window has all 17,664 expected timestamps.
There are zero duplicate timestamps and zero off-quarter-hour timestamps.
The source actually begins at 2018-06-30 16:00 UTC, i.e. 1 July 2018 00:00 local.
July is complete (2,976 rows). Therefore 'earliest six complete months' is not
accurate for August-January. Retain the prespecified dates and describe them as
the prespecified six-month window. The original proposal has not been edited.

Development quality, August-November only
Month       Rows expected   Rows present   Invalid power   Missing grid
August          2,976          2,976             0              0
September       2,880          2,880             0              0
October         2,976          2,976             0              0
November        2,880          2,880             0              0
Total          11,712         11,712             0              0

All fourteen numeric fields have zero missing, nonnumeric or nonfinite values.
No development power falls below zero or above 20 MW. The observed valid power
range is 0 to 18.985161 MW. Simple domain checks found no negative irradiance,
negative wind speed, humidity outside 0-100, wind direction outside 0-360, or
nonpositive pressure. This establishes basic intake integrity, not a finding
that plant faults, curtailment, sensor bias or all operational anomalies are absent.
Metadata text decodes correctly as UTF-8, including degree, plus/minus and
multiplication symbols; zero Unicode replacement characters were found.
Station capacity and coordinates also parse correctly.

Prepared development file
thesis/data/development/station01_aug_nov2018_grid.csv
11,712 rows, 21 columns. Native values are retained and no target clipping,
imputation, scaling or observation removal was performed. Appended fields:
date_time_utc, date_time_local, source_row_present, duplicate_timestamp,
power_valid_0_20_mw, power_issue. Downstream code must apply the target-validity
flag at the target timestamp, and preserve horizon-specific temporal purging.
Input timestamps at the final development origins must not pull December
targets into development training or validation.

NWP decision and M05
The CSV contains only date_time. Neither an issue time, forecast run identifier,
delivery/availability time nor per-row lead time occurs in the native header or
metadata. The original article describes daily WRF ARW3.9.1, 12UTC ECMWF inputs
and extracted 28-54-hour forecasts. This is useful background but does not
establish exactly which run produced each row or when that run was available.
Inference: operational F4 admissibility cannot be established from this release.
Decision under the proposal's explicit fallback: exclude target-time NWP from
the core experiment, unless primary evidence later resolves issue/availability
mapping before final-test access. Keep F1-F3 and all three direct horizons.
RQ1's future-NWP component must be reported as unavailable, not as showing zero
predictive value. Historical local measurements also require a declared origin
availability assumption; the source does not document telemetry latency.

Calibration and test protection
December 2018: 2,976 timestamps structurally available; outcomes unparsed.
January 2019: 2,976 timestamps structurally available; outcomes unparsed.
The intake first decodes only the timestamp before deciding whether a row is
within August-November. Nondevelopment outcomes are neither decoded nor profiled.
Byte streaming for archive/station checksums does not produce outcome summaries.
No January target values, descriptive statistics, features, predictions or
metrics are present in any generated output. No December outcomes were used.

Source evidence and repeatability
Data: {dataset_url}
Author repository: https://github.com/yaotc/PVODataset
Original article DOI: https://doi.org/10.1016/j.solener.2021.09.050
Readable author copy: {paper_url}
The publisher direct page returned HTTP403; ETH's record is metadata only. The
author repository links the readable ResearchGate copy. No access restriction
was bypassed, and no alternative dataset was substituted.
Run audit_pvod_intake.py then build_readiness_review.py using the bundled Python.
Source manifest and intake_audit.json include source identities, checksums,
schema, per-month quality checks and the protected-outcome boundary.

Main proposal preservation
SHA256 d747bdf1a8f1ac1225ef810bb323dd4e842f184eae8e6d8cc1828a029c042d68
matches the controlling original. This note is a research audit record, not
submission-ready thesis prose or a change to the approved research questions.
'''
(HERE/'Data_Readiness_Review_20261012.txt').write_text(review,encoding='utf-8')
print(json.dumps({'manifest':str(HERE/'source_manifest.json'),'review':str(HERE/'Data_Readiness_Review_20261012.txt'),
                  'proposal_unchanged':True,'checks':len(audit['checks_passed']),'all_pass':all(audit['checks_passed'].values())},indent=2))
