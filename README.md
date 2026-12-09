# Station01 photovoltaic power forecasting — thesis source code

This archive contains the scientific implementation for the Liverpool John Moores University thesis study of PVOD v1.0 Version 4, Station01. The original experiment uses August–November 2018 for development, December 2018 for calibration and January 2019 for evaluation at 1, 3 and 24 hours. The later adapted TSMixer/LSTM comparison uses February–May 2019 as a supplementary evaluation period with uncertain prior outcome exposure.

## Technical distribution

The source package contains the Station01 research code, validation scripts, configuration and technical execution records. Working AI-assisted editorial drafts are excluded. Historical execution records retain the original artifact names and checksum references used by the validation code.

- [Station01 results archive on Google Drive](https://drive.google.com/file/d/18lax6MC4fwTOWMOXpix28TB8jqsbMfb0/view)
- [Source and results downloads on GitHub Releases](https://github.com/Satishchahar1/EXPLAINABLE-SOLAR-ENERGY-FORECASTING-/releases)

## Where to start

| Folder | Contents |
| --- | --- |
| `thesis/data_audit/` | Station intake, source archive verification, data dictionary and preparation review builder |
| `thesis/protocol/` | Original settings, temporal rules, timing and resource amendments, January stage plan and protocol checks |
| `thesis/research/` | Features, naive forecasts, SARIMA, Extra Trees, LightGBM, CatBoost, chronological Ridge stacking, SHAP and blocked permutation, conformal/ACI, bootstrap, readout and experiment notebook builder |
| `thesis/extensions/marker_response_20261021_v2/` | Accepted supplementary implementation, settings, neural environment, training freeze, readout, synthetic and evidence-dependent validation code |
| `thesis/extensions/marker_response_20261021/` | Earlier neural implementation retained for comparison with the v2 checkpoint-resume repair |

The original experiment's stage order is intake → development features and naive benchmarks → SARIMA and tree development search → Ridge stacking and point comparison → explanation analysis → December calibration and January evaluation. The corresponding driver is `stage3_pipeline.py` for the December and January phases. The frozen primary interval recipients were SARIMA, Ridge and Extra Trees at 1, 3 and 24 hours respectively. The supplementary `src/run_extension.py` separates inspection, pilot, tuning, final fitting, inference and evaluation. Its model definitions, chronological windows, calibrated intervals, metrics and baseline adapters are in `src/neural_extension.py`.

## Inspect and run synthetic checks

Extract the archive and use its top-level folder as the working directory. The historical scientific environments used Python 3.12.14 on Windows. A fresh virtual environment with the packages recorded in `thesis/research/requirements.lock.txt` is the starting point for the original methods. The neural environment is separate and its lock is `thesis/extensions/marker_response_20261021_v2/evidence/requirements-neural.lock.txt`. It records `torch==2.14.1+cu126`. A compatible PyTorch wheel source, GPU and driver are required for that CUDA build. The original `requirements.in` and supplementary `requirements-neural.in` record direct dependencies. Notebook construction additionally imports `nbformat`; executing the notebook needs the Jupyter/IPython dependencies and its referenced historical inputs.

With Python and the base research dependencies available, the following checks use synthetic inputs and require neither the dataset nor trained weights. The exclusions identify tests that need the historical PVOD grid or baseline receipt. Run the two commands separately.

```text
python -m pytest -q thesis/protocol/test_temporal_rules.py thesis/research/test_development_baselines.py thesis/research/test_feature_engine.py thesis/research/test_stage3_rules.py -k "not audited_real_development and not extended_features_exactly_match_frozen_development and not extended_features_reject_out_of_scope"
python -m pytest -q thesis/extensions/marker_response_20261021_v2/tests/test_temporal_independent.py thesis/extensions/marker_response_20261021_v2/tests/test_statistics_and_guards.py thesis/extensions/marker_response_20261021_v2/tests/test_protocol_and_resources.py -k "not original_artifacts_match_baseline_preservation_manifest"
```

## Prepare the external dataset in a scratch copy

1. Obtain the exact `PVODdatasets_v1.0.zip` from the [Science Data Bank Version 4 file record](https://www.scidb.cn/en/file?fid=6197068d00eb5848da3afc08&mode=front). The [dataset DOI landing page](https://doi.org/10.11922/sciencedb.01094) can show a newer version. The exact file has 7,983,824 bytes, MD5 `5cb8ebfb4cdc99973deacf1bea8bacc3` and SHA-256 `0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e`. The publisher's file record gives the dataset citation and terms. The original dataset article is [Yao et al., Solar Energy](https://doi.org/10.1016/j.solener.2021.09.050).
2. Create `thesis/data/raw/PVOD_v1_0_V4/` and place an unmodified copy of the downloaded archive there. From the extracted root, run `python thesis/data_audit/audit_pvod_intake.py`. The script validates the archive, marks the staged raw copy read-only and creates the development grid and its intake sidecars. The original development grid at `thesis/data/development/station01_aug_nov2018_grid.csv` contains 11,712 August–November rows and has SHA-256 `d4f1ee99717fe4d0532f9b22591bdce37c4fb581588c415f1bf1bb3556f01db4`. Power is already in MW, and the station capacity is 20 MW.
3. The development-only naive benchmark can use the newly generated grid and intake audit. From the extracted root run `python thesis/research/development_baselines.py thesis/data/development/station01_aug_nov2018_grid.csv --timestamp-column date_time_local --power-column power --power-unit MW --output-dir work/development_baselines`.

## Historical runs and limits

The package contains source and settings. Observation files, derived grids, accepted predictions and empirical outputs, fitted weights, checkpoints, personal material, manuscript and assessment records, and environments are external. The notebook builder reconstructs the notebook structure, while populating its evidence displays requires the original run artifacts. The authors' separately published [PVOD Python toolkit](https://github.com/yaotc/PVODataset) was consulted as a source for the data audit. It is external to this thesis implementation, and this archive grants no additional license.

The included protocol views use package-relative paths. The original frozen protocol and associated receipts use checksums and bind the historical environment and files. The old checksum guards are preserved in the software. They will reject the path-edited protocol view, and the supplementary runner also needs a preserved baseline manifest with its bound tree, Ridge, SARIMA and original evaluation inputs. Restoring or relocating those stages requires a separate workspace, the exact authorized artifacts and an explicitly identified and verified execution context. Preserve the original manifests and checksums. The source archive alone cannot reproduce the accepted results end to end. In particular, the January results belong to the original evaluation and a new run cannot establish new unseen status for that period.

`SOURCE_MANIFEST.json` records the SHA-256 and byte count of each packaged file. For path-edited files it also records the original hash. Numerical algorithm source is preserved byte for byte. Package-relative paths are for review and for locating prerequisites.
