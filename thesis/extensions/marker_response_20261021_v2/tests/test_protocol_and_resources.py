"""Fail-closed scientific settings and resource limits without machine pressure."""
from copy import deepcopy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import neural_extension as ne
import run_extension as re
from conftest import EXTENSION


@pytest.mark.parametrize("keys,altered", [
    (("study", "sequence_length"), 95), (("study", "horizons_steps"), [4, 12, 95]),
    (("inputs", "nwp_enabled"), True), (("inputs", "imputation"), True),
    (("selection", "candidates_per_family_horizon"), 9), (("training", "max_epochs"), 101),
    (("training", "final_seeds"), [1229674]), (("evaluation", "bootstrap", "replicates"), 100),
    (("resources", "simultaneous_fits"), 2), (("preserve_original_january",), False),
    (("unseen_test_claim_allowed",), True),
])
def test_changed_scientific_settings_refused(keys, altered):
    protocol = ne.read_json(EXTENSION / "protocol.json")
    target = protocol
    for key in keys[:-1]: target = target[key]
    target[keys[-1]] = altered
    with pytest.raises(ValueError, match="protocol setting"):
        ne.validate_protocol(protocol)


def test_current_protocol_settings_match_prespecified_implementation():
    result = ne.validate_protocol(ne.read_json(EXTENSION / "protocol.json"))
    assert result["checked_settings"] >= 70


@pytest.mark.parametrize("cpus,expected", ((4, 3), (8, 6), (32, 8), (None, 1)))
def test_cpu_threads_respect_machine_eighty_percent_and_project_eight_limit(monkeypatch, cpus, expected):
    record = {}
    class Process:
        def cpu_affinity(self, selected=None):
            if selected is None: return list(range(32))
            record["affinity"] = selected
    cuda = SimpleNamespace(is_available=lambda: False)
    backend = SimpleNamespace(cudnn=SimpleNamespace(), cuda=SimpleNamespace(matmul=SimpleNamespace()))
    torch = SimpleNamespace(
        set_num_interop_threads=lambda n: None, set_num_threads=lambda n: record.update(threads=n),
        manual_seed=lambda seed: None, use_deterministic_algorithms=lambda value: record.update(deterministic=value),
        cuda=cuda, backends=backend,
    )
    monkeypatch.setattr(ne, "_torch", lambda: torch)
    monkeypatch.setattr(ne.os, "cpu_count", lambda: cpus)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=Process))
    ne.configure_runtime(1229674, "cpu")
    assert record["threads"] == expected and len(record["affinity"]) == expected
    assert record["deterministic"] is True
    assert backend.cudnn.benchmark is False and backend.cudnn.allow_tf32 is False


@pytest.mark.parametrize("period", ("calibration", "evaluation"))
@pytest.mark.parametrize("stage", ("devpilot", "tune", "final"))
def test_later_access_journal_locks_any_further_model_fits(tmp_path, period, stage):
    runner = re.Runner.__new__(re.Runner)
    runner.output = tmp_path
    folder = tmp_path / period
    folder.mkdir()
    (folder / "access_started.json").write_text("{}")
    runner.development = lambda: pytest.fail("Training data reached after later-outcome access")
    runner.verify_stage = lambda name: pytest.fail("Fit stage verification reached after later-outcome access")
    with pytest.raises(ValueError, match="locked"):
        getattr(runner, stage)()


@pytest.mark.parametrize("limits", ({"max_epochs": 101}, {"min_epochs": 21, "max_epochs": 20}, {"patience": 0}))
def test_invalid_epoch_budget_rejected_before_torch(limits, monkeypatch):
    monkeypatch.setattr(ne, "_torch", lambda: pytest.fail("Torch reached before budget validation"))
    with pytest.raises(ValueError, match="Epoch limits"):
        ne.fit_model(None, ne.candidate_grid()[0], "LSTM", 1229674, **limits)


def test_future_stopping_overlap_rejected_before_torch(synthetic_observations, monkeypatch):
    samples = ne.make_samples(synthetic_observations, 4, "F2")
    samples = samples.take(samples.eligible)
    train = samples.take(np.arange(800))
    stopping = samples.take(np.arange(600, 1200))
    monkeypatch.setattr(ne, "_torch", lambda: pytest.fail("Torch reached before chronology validation"))
    with pytest.raises(ValueError, match="precede"):
        ne.fit_model(train, ne.candidate_grid()[0], "LSTM", 1229674, stopping=stopping)
