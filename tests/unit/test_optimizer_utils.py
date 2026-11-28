"""Unit tests for the optimizer's helpers: samplers, parameter names and ``suggest``."""

import optuna
import pytest
from optuna.trial import FixedTrial
from torch import nn

from pnpxai.core.modality import ImageModality, TextModality
from pnpxai.evaluator.optimizer.suggestor import map_suggest_method, suggest
from pnpxai.evaluator.optimizer.types import OptimizationOutput
from pnpxai.evaluator.optimizer.utils import (
    get_default_n_trials,
    load_sampler,
    nest_params,
)
from pnpxai.explainers import IntegratedGradients, SmoothGrad
from pnpxai.explainers.utils.baselines import (
    GaussianBlurBaselineFunction,
    MeanBaselineFunction,
    ZeroBaselineFunction,
)
from pnpxai.explainers.utils.postprocess import Identity, L2Norm, MinMax, PostProcessor


@pytest.fixture
def model():
    return nn.Sequential(nn.Flatten(), nn.Linear(12, 2))


class TestNestParams:
    def test_nests_dotted_names(self):
        flat = {
            "explainer.n_steps": 20,
            "explainer.baseline_fn.method": "zeros",
            "postprocessor.pooling_fn.method": "sumpos",
        }
        assert nest_params(flat) == {
            "explainer": {"n_steps": 20, "baseline_fn": {"method": "zeros"}},
            "postprocessor": {"pooling_fn": {"method": "sumpos"}},
        }

    def test_keeps_plain_names(self):
        assert nest_params({"seed": 1}) == {"seed": 1}
        assert nest_params({}) == {}


class TestSamplers:
    @pytest.mark.parametrize(
        "name, kwargs, expected_type",
        [
            ("random", {"seed": 0}, optuna.samplers.RandomSampler),
            ("tpe", {"seed": 0}, optuna.samplers.TPESampler),
            ("grid", {"search_space": {"x": [1, 2]}}, optuna.samplers.GridSampler),
        ],
    )
    def test_load_sampler(self, name, kwargs, expected_type):
        assert isinstance(load_sampler(name, **kwargs), expected_type)

    def test_load_sampler_rejects_an_unknown_name(self):
        with pytest.raises(KeyError):
            load_sampler("annealing")

    def test_default_number_of_trials(self):
        assert get_default_n_trials("random") == 50
        assert get_default_n_trials("tpe") == 50
        # A grid search stops by itself once the grid is exhausted.
        assert get_default_n_trials("grid") is None


class TestMapSuggestMethod:
    def test_maps_value_types_to_trial_methods(self):
        trial = FixedTrial({})
        assert map_suggest_method(trial, int) == trial.suggest_int
        assert map_suggest_method(trial, float) == trial.suggest_float
        assert map_suggest_method(trial, list) == trial.suggest_categorical

    def test_returns_none_for_other_types(self):
        assert map_suggest_method(FixedTrial({}), ZeroBaselineFunction) is None


class TestSuggest:
    def test_sets_numeric_tunables_from_the_trial(self, model):
        explainer = SmoothGrad(model)
        trial = FixedTrial({"explainer.noise_level": 0.25, "explainer.n_iter": 30})

        tuned = suggest(trial, explainer, ImageModality(), key="explainer")

        assert (tuned.noise_level, tuned.n_iter) == (0.25, 30)

    def test_returns_a_copy_and_keeps_the_original(self, model):
        explainer = SmoothGrad(model, noise_level=0.1, n_iter=20)
        trial = FixedTrial({"explainer.noise_level": 0.5, "explainer.n_iter": 10})

        tuned = suggest(trial, explainer, ImageModality(), key="explainer")

        assert tuned is not explainer and tuned.model is model
        assert (explainer.noise_level, explainer.n_iter) == (0.1, 20)

    def test_parameter_names_are_prefixed_with_the_key(self, model):
        trial = FixedTrial({"noise_level": 0.25, "n_iter": 30})
        tuned = suggest(trial, SmoothGrad(model), ImageModality())
        assert (tuned.noise_level, tuned.n_iter) == (0.25, 30)

        with pytest.raises(ValueError):
            suggest(trial, SmoothGrad(model), ImageModality(), key="explainer")

    def test_selects_a_utility_function_by_name(self, model):
        trial = FixedTrial({"explainer.n_steps": 30, "explainer.baseline_fn.method": "zeros"})
        tuned = suggest(trial, IntegratedGradients(model), ImageModality(), key="explainer")

        assert tuned.n_steps == 30
        assert isinstance(tuned.baseline_fn, ZeroBaselineFunction)

    def test_tunes_the_parameters_of_the_selected_function(self, model):
        trial = FixedTrial(
            {
                "explainer.n_steps": 30,
                "explainer.baseline_fn.method": "gaussian_blur",
                "explainer.baseline_fn.kernel_size_x": 3,
                "explainer.baseline_fn.kernel_size_y": 5,
                "explainer.baseline_fn.sigma_x": 0.5,
                "explainer.baseline_fn.sigma_y": 1.0,
            }
        )
        baseline_fn = suggest(
            trial, IntegratedGradients(model), ImageModality(), key="explainer"
        ).baseline_fn

        assert isinstance(baseline_fn, GaussianBlurBaselineFunction)
        assert (baseline_fn.kernel_size_x, baseline_fn.kernel_size_y) == (3, 5)
        assert (baseline_fn.sigma_x, baseline_fn.sigma_y) == (0.5, 1.0)

    def test_the_modality_supplies_default_arguments(self, model):
        trial = FixedTrial({"explainer.n_steps": 30, "explainer.baseline_fn.method": "mean"})
        baseline_fn = suggest(
            trial, IntegratedGradients(model), ImageModality(channel_dim=1), key="explainer"
        ).baseline_fn

        assert isinstance(baseline_fn, MeanBaselineFunction) and baseline_fn.dim == 1

    def test_only_the_modality_s_functions_can_be_selected(self, model):
        # Text offers the token baseline only.
        trial = FixedTrial({"explainer.n_steps": 30, "explainer.baseline_fn.method": "zeros"})
        with pytest.raises(ValueError):
            suggest(trial, IntegratedGradients(model), TextModality(), key="explainer")

    def test_tunes_both_steps_of_a_postprocessor(self):
        trial = FixedTrial(
            {
                "postprocessor.pooling_fn.method": "l2norm",
                "postprocessor.normalization_fn.method": "minmax",
            }
        )
        tuned = suggest(
            trial,
            PostProcessor.from_name("sumpos", "identity", channel_dim=1),
            ImageModality(channel_dim=1),
            key="postprocessor",
        )

        assert isinstance(tuned.pooling_fn, L2Norm) and tuned.pooling_fn.channel_dim == 1
        assert isinstance(tuned.normalization_fn, MinMax)

    def test_forced_parameters_are_not_asked_from_the_trial(self):
        forced = Identity()
        # The trial has no pooling parameter, so asking it for one would raise.
        trial = FixedTrial({"postprocessor.normalization_fn.method": "identity"})

        tuned = suggest(
            trial,
            PostProcessor.from_name("sumpos", "minmax", channel_dim=-1),
            TextModality(),
            key="postprocessor",
            force_params={"pooling_fn": forced},
        )

        assert tuned.pooling_fn is forced
        assert isinstance(tuned.normalization_fn, Identity)


class TestOptimizationOutput:
    def test_holds_the_three_results(self, model):
        explainer = SmoothGrad(model)
        postprocessor = PostProcessor.from_name("sumpos", "identity", 1)
        study = optuna.create_study()

        output = OptimizationOutput(explainer, postprocessor, study)

        assert output.explainer is explainer
        assert output.postprocessor is postprocessor
        assert output.study is study
