import multiprocessing as mp
from pathlib import Path
import pickle

import configobj
import emcee
import numpy as np
import pytest
from scipy.stats import norm

import mcmcfit
from CVModel import construct_model
from mcmc_utils import initialise_walkers
from pickle_utils import ln_like, ln_prior, ln_prob


class SmallModel:
    def __init__(self):
        self.dynasty_par_vals = [1.0]
        self.priors = [norm()]

    def ln_like(self):
        return -self.dynasty_par_vals[0] ** 2


@pytest.fixture
def model(tmp_path):
    example = Path(__file__).resolve().parents[1] / "test_data"
    config = configobj.ConfigObj(str(example / "mcmc_input.dat"), encoding="utf-8")
    config["useGP"] = "0"
    config["file_0"] = str(example / config["file_0"])
    config.filename = str(tmp_path / "input.dat")
    config.write()
    return construct_model(config.filename)


def test_wrappers_update_model_and_preserve_probability_calculation(model):
    vectors = [np.array(model.dynasty_par_vals), np.array(model.dynasty_par_vals)]
    vectors[1][0] *= 1.001

    for index, vector in enumerate(vectors):
        model.dynasty_par_vals = vector
        prior = np.sum([p.pdf(v) for p, v in zip(model.priors, vector)])
        likelihood = model.ln_like()

        for func, expected in (
            (ln_prior, prior),
            (ln_like, likelihood),
            (ln_prob, prior + likelihood),
        ):
            model.dynasty_par_vals = vectors[1 - index]
            assert func(vector, model) == pytest.approx(expected)
            np.testing.assert_allclose(model.dynasty_par_vals, vector)


def test_spawned_sampler_receives_pickled_model(model):
    vector = np.array(model.dynasty_par_vals)
    positions = np.array([vector, vector.copy()])
    positions[1, 0] *= 1.001
    expected_model = pickle.loads(pickle.dumps(model))
    expected = [ln_prob(position, expected_model) for position in positions]

    with mp.get_context("spawn").Pool(2) as pool:
        sampler = emcee.EnsembleSampler(
            2, len(vector), ln_prob, args=(model,), pool=pool
        )
        actual, _ = sampler.compute_log_prob(positions)

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(model.dynasty_par_vals, vector)


def test_walker_initialisation_passes_model_on_retry(monkeypatch):
    model = object()
    seen = []

    def prior(vector, received_model):
        seen.append((vector.copy(), received_model))
        return 0.0 if vector[0] > 0 else -np.inf

    monkeypatch.setattr(
        emcee.utils, "sample_ball", lambda *args, **kwargs: [[1.0], [-1.0]]
    )
    walkers = initialise_walkers(
        np.array([1.0]), np.array([0.0]), 2, prior, model
    )

    np.testing.assert_allclose(walkers, [[1.0], [1.0]])
    assert len(seen) > 2
    assert all(received is model for _, received in seen)


def test_run_uses_model_for_walker_initialisation_and_sampler(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mcmcfit, "p0_scatter_1", np.array([0.1]), raising=False)
    monkeypatch.setattr(mcmcfit, "p0_scatter_2", np.array([0.05]), raising=False)
    monkeypatch.setattr(mcmcfit, "nburn", 2, raising=False)
    monkeypatch.setattr(mcmcfit, "nprod", 2, raising=False)
    monkeypatch.setattr(mcmcfit, "double_burnin", True, raising=False)
    model = SmallModel()

    with mp.get_context("spawn").Pool(2) as pool:
        sampler = mcmcfit.run(4, 1, ln_prob, ln_prior, [1.0], model, pool)

    assert sampler.log_prob_fn.args == (model,)
    assert sampler.get_chain().shape == (2, 4, 1)
