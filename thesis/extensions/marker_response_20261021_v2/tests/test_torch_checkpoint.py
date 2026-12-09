"""Small CPU-only synthetic fits; no PVOD data or saved PVOD models opened."""
import numpy as np
import pytest

import neural_extension as ne

torch = pytest.importorskip("torch")
torch.set_num_threads(2)


@pytest.mark.parametrize("family", ("LSTM", "TSMixer"))
@pytest.mark.parametrize("group,channels", (("F2", 1), ("F3", 8)))
def test_architecture_shapes_gradients_and_state_reload(family, group, channels, tmp_path):
    torch.manual_seed(17)
    model = ne.make_model(family, group, 32)
    sequence = torch.randn(3, 96, channels)
    known = torch.randn(3, 7)
    values = model(sequence, known)
    assert values.shape == (3,) and torch.isfinite(values).all()
    values.square().sum().backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    model.eval()
    before = model(sequence, known).detach().numpy()
    path = tmp_path / "state.pt"
    torch.save(model.state_dict(), path)
    reloaded = ne.make_model(family, group, 32)
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    reloaded.eval()
    np.testing.assert_array_equal(before, reloaded(sequence, known).detach().numpy())


def test_actual_checkpoint_resume_matches_uninterrupted_cpu_fit_and_refuses_changed_signature(synthetic_observations, tmp_path):
    samples = ne.make_samples(synthetic_observations, 4, "F2")
    eligible = samples.take(samples.eligible)
    training = eligible.take(np.arange(672))
    testing = eligible.take(np.arange(700, 710))
    config = ne.candidate_grid()[0]
    checkpoint = tmp_path / "resume.pt"
    signature = ne.object_hash({"scope": "synthetic-only", "source": ne.file_hash(ne.__file__),
                                "candidate": config, "seed": ne.SEEDS[0]})
    ne.fit_model(training, config, "TSMixer", ne.SEEDS[0], fixed_epochs=1,
                 checkpoint=checkpoint, signature=signature)
    resumed, scaler, record = ne.fit_model(training, config, "TSMixer", ne.SEEDS[0], fixed_epochs=2,
                                          checkpoint=checkpoint, signature=signature)
    uninterrupted, fresh_scaler, fresh_record = ne.fit_model(training, config, "TSMixer", ne.SEEDS[0], fixed_epochs=2)
    got = ne.predict_model(resumed, testing, scaler)
    expected = ne.predict_model(uninterrupted, testing, fresh_scaler)
    np.testing.assert_array_equal(got, expected)
    assert record["epochs_run"] == fresh_record["epochs_run"] == 2
    assert scaler.to_dict() == fresh_scaler.to_dict()
    with pytest.raises(ValueError, match="signature"):
        ne.fit_model(training, config, "TSMixer", ne.SEEDS[0], fixed_epochs=2,
                     checkpoint=checkpoint, signature="changed-code-data-protocol")
    # Already-completed checkpoint reload is read-only with respect to parameters.
    reloaded, again_scaler, again_record = ne.fit_model(training, config, "TSMixer", ne.SEEDS[0], fixed_epochs=2,
                                                     checkpoint=checkpoint, signature=signature)
    np.testing.assert_array_equal(got, ne.predict_model(reloaded, testing, again_scaler))
    assert again_record["epochs_run"] == 2 and np.isfinite(got).all()


def test_neural_issuance_survives_missing_future_target_and_rejects_nonfinite_output(synthetic_observations):
    frame = synthetic_observations
    target = frame.index[600]
    missing = frame.copy()
    missing.loc[target, "power"] = np.nan
    train = ne.make_samples(frame, 4, "F2")
    scaler = ne.Standardizer.fit(train.take(train.eligible & (train.target_times < target)))
    a = ne.make_samples(frame, 4, "F2", target, target + ne.STEP)
    b = ne.make_samples(missing, 4, "F2", target, target + ne.STEP)
    model = ne.make_model("LSTM", "F2", 32)
    np.testing.assert_array_equal(ne.predict_model(model, a, scaler), ne.predict_model(model, b, scaler))
    class Nonfinite(torch.nn.Module):
        def forward(self, history, known):
            return torch.full((len(history),), float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        ne.predict_model(Nonfinite(), b, scaler)
