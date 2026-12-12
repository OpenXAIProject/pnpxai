"""Integration tests: the optimizer tuning explainers and post-processors
against a metric through Optuna.
"""

import pytest
import torch
from optuna.study import StudyDirection
from optuna.trial import TrialState

from pnpxai.core.modality import ImageModality, TextModality
from pnpxai.evaluator.metrics import AbPC, Complexity, Sensitivity
from pnpxai.evaluator.optimizer import Objective, optimize
from pnpxai.explainers import (
    Explainer,
    Gradient,
    IntegratedGradients,
    KernelShap,
    Lime,
    SmoothGrad,
)
from pnpxai.explainers.utils.postprocess import (
    POOLING_FUNCTIONS_FOR_IMAGE,
    Identity,
    PostProcessor,
    SumPos,
)
from tests.toy_models import SmallCNN, TinyTextNet, quadrant_images, random_token_ids

POOLING = "postprocessor.pooling_fn.method"
NORMALIZATION = "postprocessor.normalization_fn.method"


class CountingGradient(Explainer):
    """Gradient that records how often it is asked to explain."""

    def __init__(self, model):
        super().__init__(model)
        self.n_calls = 0

    def attribute(self, inputs, targets):
        self.n_calls += 1
        return Gradient(self.model).attribute(inputs, targets)


class ConstantExplainer(Explainer):
    """A map that does not depend on the input at all."""

    def attribute(self, inputs, targets):
        return torch.ones_like(inputs)


class ZeroExplainer(Explainer):
    """All-zero maps: constant, so min-max scaling has no range to work with."""

    def attribute(self, inputs, targets):
        return torch.zeros_like(inputs)


class SometimesUndefined(Explainer):
    """Returns maps that are not numbers for one value of its tunable parameter."""

    def __init__(self, model, undefined=False):
        super().__init__(model)
        self.undefined = undefined

    def attribute(self, inputs, targets):
        return torch.full_like(inputs, float("nan") if self.undefined else 1.0)

    def get_tunables(self):
        return {"undefined": (list, {"choices": [True, False]})}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SmallCNN().eval()


@pytest.fixture
def images():
    return quadrant_images(4)


@pytest.fixture
def targets(model, images):
    return model(images).argmax(-1)


@pytest.fixture
def make_objective(model, images, targets):
    def make(explainer, metric=None):
        return Objective(
            explainer=explainer,
            postprocessor=PostProcessor.from_name("sumpos", "identity", channel_dim=1),
            metric=metric or Complexity(model),
            modality=ImageModality(),
            inputs=images,
            targets=targets,
        )

    return make


class TestOptimize:
    def test_runs_the_requested_number_of_trials(self, model, make_objective):
        study = optimize(make_objective(Gradient(model)), sampler="random", n_trials=6, seed=0)

        assert len(study.trials) == 6
        assert all(trial.state == TrialState.COMPLETE for trial in study.trials)

    @pytest.mark.parametrize(
        "direction, pick, expected_direction",
        [("minimize", min, StudyDirection.MINIMIZE), ("maximize", max, StudyDirection.MAXIMIZE)],
    )
    def test_the_best_trial_follows_the_direction(
        self, model, make_objective, direction, pick, expected_direction
    ):
        study = optimize(
            make_objective(Gradient(model)),
            direction=direction,
            sampler="random",
            n_trials=8,
            seed=0,
        )

        assert study.direction == expected_direction
        assert study.best_value == pick(trial.value for trial in study.trials)

    def test_the_same_seed_repeats_the_search(self, model, make_objective):
        def run(seed):
            study = optimize(
                make_objective(Gradient(model)), sampler="random", n_trials=6, seed=seed
            )
            return [(trial.params, trial.value) for trial in study.trials]

        assert run(3) == run(3)
        assert [params for params, _ in run(3)] != [params for params, _ in run(4)]

    def test_the_objective_is_the_metric_summed_over_the_samples(
        self, model, make_objective, images, targets
    ):
        study = optimize(make_objective(Gradient(model)), sampler="random", n_trials=4, seed=0)
        postprocessor = study.best_trial.user_attrs["postprocessor"]

        scores = Complexity(model).evaluate(
            images, targets, postprocessor(Gradient(model).attribute(images, targets))
        )

        assert study.best_value == pytest.approx(scores.sum().item())

    def test_a_metric_that_explains_again_is_given_the_post_processor(
        self, model, make_objective
    ):
        # Sensitivity compares the pooled map with pooled maps of noisy inputs.
        objective = make_objective(ConstantExplainer(model), metric=Sensitivity(model, n_iter=2))
        search_space = {POOLING: ["sumpos", "l1norm"], NORMALIZATION: ["identity"]}

        study = optimize(objective, direction="minimize", sampler="grid", search_space=search_space)

        assert [trial.value for trial in study.trials] == [0.0, 0.0]

    def test_the_best_trial_carries_the_tuned_components(self, model, make_objective):
        study = optimize(make_objective(SmoothGrad(model)), sampler="random", n_trials=4, seed=0)
        best = study.best_trial
        explainer, postprocessor = best.user_attrs["explainer"], best.user_attrs["postprocessor"]

        assert isinstance(explainer, SmoothGrad)
        assert explainer.noise_level == best.params["explainer.noise_level"]
        assert explainer.n_iter == best.params["explainer.n_iter"]
        assert type(postprocessor.pooling_fn) is POOLING_FUNCTIONS_FOR_IMAGE[best.params[POOLING]]

    def test_suggested_values_stay_inside_the_declared_ranges(self, model, make_objective):
        study = optimize(make_objective(SmoothGrad(model)), sampler="random", n_trials=8, seed=0)

        for trial in study.trials:
            assert 0.05 <= trial.params["explainer.noise_level"] <= 0.95
            assert trial.params["explainer.n_iter"] in range(10, 101, 10)
            assert trial.params[POOLING] in POOLING_FUNCTIONS_FOR_IMAGE
            assert trial.params[NORMALIZATION] in ("minmax", "identity")

    def test_utility_functions_are_tuned_under_nested_names(self, model, make_objective):
        study = optimize(
            make_objective(IntegratedGradients(model)), sampler="random", n_trials=3, seed=0
        )

        expected = {"explainer.n_steps", "explainer.baseline_fn.method", POOLING, NORMALIZATION}
        for trial in study.trials:
            assert expected <= set(trial.params)

    def test_the_given_components_are_not_changed(self, model, make_objective):
        explainer = SmoothGrad(model, noise_level=0.1, n_iter=20)
        objective = make_objective(explainer)

        optimize(objective, sampler="random", n_trials=3, seed=0)

        assert (explainer.noise_level, explainer.n_iter) == (0.1, 20)
        assert objective.explainer is explainer
        assert isinstance(objective.postprocessor.pooling_fn, SumPos)

    def test_a_grid_search_visits_every_combination_once(self, model, make_objective):
        search_space = {POOLING: ["sumpos", "l1norm", "maxnorm"], NORMALIZATION: ["identity"]}

        study = optimize(make_objective(Gradient(model)), sampler="grid", search_space=search_space)

        assert sorted(trial.params[POOLING] for trial in study.trials) == [
            "l1norm", "maxnorm", "sumpos",
        ]


class TestRepeatedParameters:
    def test_a_repeated_combination_is_not_explained_again(self, model, make_objective):
        explainer = CountingGradient(model)

        # Twenty combinations of pooling and normalization, forty trials.
        study = optimize(make_objective(explainer), sampler="random", n_trials=40, seed=0)

        combinations = {tuple(sorted(trial.params.items())) for trial in study.trials}
        assert len(combinations) < 40
        assert explainer.n_calls == len(combinations)

    def test_a_repeated_combination_gets_the_same_value(self, model, make_objective):
        study = optimize(
            make_objective(CountingGradient(model)), sampler="random", n_trials=40, seed=0
        )

        values = {}
        for trial in study.trials:
            values.setdefault(tuple(sorted(trial.params.items())), set()).add(trial.value)
        assert all(len(seen) == 1 for seen in values.values())


class TestFailedTrials:
    def test_a_trial_with_undefined_maps_fails_without_stopping_the_search(
        self, model, make_objective
    ):
        search_space = {
            "explainer.undefined": [True, False],
            POOLING: ["sumpos"],
            NORMALIZATION: ["identity"],
        }

        study = optimize(
            make_objective(SometimesUndefined(model)),
            direction="minimize",
            sampler="grid",
            search_space=search_space,
        )

        states = {trial.params["explainer.undefined"]: trial.state for trial in study.trials}
        assert states == {True: TrialState.FAIL, False: TrialState.COMPLETE}
        assert study.best_trial.params["explainer.undefined"] is False

    def test_a_constant_map_is_scored_under_every_normalization(self, model, make_objective):
        search_space = {POOLING: ["sumpos"], NORMALIZATION: ["minmax", "identity"]}

        study = optimize(
            make_objective(ZeroExplainer(model)),
            direction="minimize",
            sampler="grid",
            search_space=search_space,
        )

        assert {trial.state for trial in study.trials} == {TrialState.COMPLETE}
        assert {trial.value for trial in study.trials} == {0.0}


class TestTextModality:
    @pytest.fixture
    def text_model(self):
        torch.manual_seed(0)
        return TinyTextNet().eval()

    @pytest.mark.parametrize("explainer_type", [KernelShap, Lime], ids=["KernelShap", "Lime"])
    def test_token_level_explainers_skip_pooling(self, explainer_type, text_model):
        # KernelSHAP and LIME already return one value per token, so the
        # objective fixes the pooling step instead of asking the trial for it.
        modality = TextModality(mask_token_id=0)
        input_ids = random_token_ids(3)
        objective = Objective(
            explainer=explainer_type(
                text_model,
                feature_mask_fn=modality.get_default_feature_mask_fn(),
                baseline_fn=modality.get_default_baseline_fn(),
            ),
            postprocessor=PostProcessor.from_name("sumpos", "identity", channel_dim=-1),
            metric=AbPC(
                text_model, baseline_fn=modality.get_default_baseline_fn(), channel_dim=-1
            ),
            modality=modality,
            inputs=input_ids,
            targets=text_model(input_ids).argmax(-1),
        )

        # One grid point, with identity normalization so the map stays defined.
        search_space = {
            "explainer.n_samples": [20],
            "explainer.baseline_fn.method": ["token"],
            "explainer.feature_mask_fn.method": ["no_mask_1d"],
            NORMALIZATION: ["identity"],
        }

        study = optimize(objective, sampler="grid", search_space=search_space)

        (trial,) = study.trials
        assert trial.state == TrialState.COMPLETE
        assert set(trial.params) == set(search_space)
        assert isinstance(study.best_trial.user_attrs["postprocessor"].pooling_fn, Identity)


class TestObjective:
    def test_data_can_be_set_after_construction(self, model, images, targets):
        objective = Objective(
            Gradient(model),
            PostProcessor.from_name("sumpos", "identity", 1),
            Complexity(model),
            ImageModality(),
        )
        assert objective.inputs is None and objective.targets is None

        assert objective.set_data(images, targets) is objective
        assert objective.inputs is images and objective.targets is targets
        assert objective.set_inputs(images[:2]) is objective
        assert objective.set_targets(targets[:2]) is objective
        assert len(objective.inputs) == len(objective.targets) == 2
