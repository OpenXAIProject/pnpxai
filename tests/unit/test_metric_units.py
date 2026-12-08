"""Unit tests for the metric base class and the arithmetic inside each metric."""

import math

import pytest
import torch
from torch import nn
from torchvision.transforms.functional import rgb_to_grayscale

from pnpxai.evaluator.metrics import AbPC, Complexity, LeRF, MoRF, MuFidelity, Sensitivity
from pnpxai.evaluator.metrics import pixel_flipping
from pnpxai.evaluator.metrics.mu_fidelity import _forward_batch
from pnpxai.explainers.base import Explainer
from pnpxai.explainers.utils.baselines import ZeroBaselineFunction
from tests.toy_models import CountingCNN, linear_classifier


class _FixedMap(Explainer):
    """An explainer that returns one stored map whatever the input is."""

    def __init__(self, model, attributions):
        super().__init__(model)
        self.attributions = attributions

    def attribute(self, inputs, targets):
        return self.attributions[: len(inputs)]


@pytest.fixture
def model():
    return linear_classifier((3, 8, 8))


@pytest.fixture
def inputs():
    return torch.randn(2, 3, 8, 8)


@pytest.fixture
def targets():
    return torch.tensor([0, 2])


class TestMetricBase:
    def test_puts_the_model_in_evaluation_mode(self, model):
        model.train()
        metric = Complexity(model)
        assert metric.model is model and not model.training
        assert metric.device == next(model.parameters()).device

    def test_set_explainer_returns_a_bound_copy(self, model):
        metric = Complexity(model)
        explainer = _FixedMap(model, torch.ones(2, 8, 8))

        bound = metric.set_explainer(explainer)

        assert bound is not metric
        assert bound.explainer is explainer and metric.explainer is None

    def test_set_explainer_rejects_an_explainer_of_another_model(self, model):
        other = _FixedMap(linear_classifier((3, 8, 8)), torch.ones(2, 8, 8))
        with pytest.raises(AssertionError, match="same model"):
            Complexity(model).set_explainer(other)

    def test_set_postprocessor_returns_a_bound_copy(self, model):
        metric = Complexity(model)

        def postprocessor(attributions):
            return attributions.sum(1)

        bound = metric.set_postprocessor(postprocessor)

        assert bound is not metric
        assert bound.postprocessor is postprocessor and metric.postprocessor is None

    def test_set_kwargs_changes_the_metric_in_place(self, model):
        metric = Complexity(model, n_bins=10)
        assert metric.set_kwargs(n_bins=4) is metric
        assert metric.n_bins == 4

    def test_copy_is_independent(self, model):
        metric = Complexity(model, n_bins=10)
        clone = metric.copy()
        clone.n_bins = 3
        assert metric.n_bins == 10 and clone.model is model

    def test_repr_shows_settings_but_not_the_model(self, model):
        assert repr(Complexity(model, n_bins=7)) == "Complexity(n_bins=7)"

    def test_needs_attributions_or_an_explainer(self, model, inputs, targets):
        with pytest.raises(Exception, match="Explainer must be set"):
            Complexity(model).evaluate(inputs, targets)


class TestComplexity:
    """Complexity is the entropy of a histogram of the map's values."""

    def evaluate(self, model, attributions, n_bins=10):
        batch = len(attributions)
        return Complexity(model, n_bins=n_bins).evaluate(
            torch.zeros(batch, 3, 8, 8), torch.zeros(batch, dtype=torch.long), attributions
        )

    def test_a_constant_map_has_zero_entropy(self, model):
        assert self.evaluate(model, torch.ones(1, 8, 8)).item() == 0.0

    def test_two_equally_frequent_values_give_ln_two(self, model):
        attributions = torch.zeros(1, 8, 8)
        attributions[0, :4] = 1.0
        assert self.evaluate(model, attributions).item() == pytest.approx(math.log(2))

    @pytest.mark.parametrize("n_bins", [4, 10, 20])
    def test_evenly_spread_values_give_the_maximum_entropy(self, model, n_bins):
        # 400 evenly spaced values fill every bin equally for these bin counts.
        attributions = torch.arange(400.0).view(1, 20, 20)
        assert self.evaluate(model, attributions, n_bins).item() == pytest.approx(
            math.log(n_bins)
        )

    def test_is_invariant_to_scale_and_shift(self, model):
        # Integer levels keep every value away from the histogram's bin edges.
        attributions = torch.randint(0, 10, (2, 8, 8)).float()
        assert torch.allclose(
            self.evaluate(model, attributions), self.evaluate(model, 5.0 * attributions - 2.0)
        )

    def test_scores_each_sample_separately(self, model):
        attributions = torch.stack([torch.ones(8, 8), torch.arange(64.0).view(8, 8)])
        scores = self.evaluate(model, attributions, n_bins=8)

        assert scores.shape == (2,)
        assert scores[0].item() == 0.0
        assert scores[1].item() == pytest.approx(math.log(8))

    def test_three_channel_maps_are_scored_on_their_grayscale(self, model):
        attributions = torch.rand(2, 3, 8, 8)
        expected = self.evaluate(model, rgb_to_grayscale(attributions).squeeze(1))
        assert torch.allclose(self.evaluate(model, attributions), expected)

    def test_rejects_maps_without_spatial_dimensions(self, model):
        with pytest.raises(AssertionError):
            self.evaluate(model, torch.ones(2, 8))

    def test_asks_the_explainer_when_no_map_is_given(self, model, inputs, targets):
        attributions = torch.randn(2, 8, 8)
        with_explainer = Complexity(model, _FixedMap(model, attributions)).evaluate(
            inputs, targets
        )
        given = Complexity(model).evaluate(inputs, targets, attributions)
        assert torch.equal(with_explainer, given)


class TestForwardBatch:
    @pytest.mark.parametrize("batch_size", [1, 3, 7, 50])
    def test_matches_one_full_forward_pass(self, batch_size):
        model = CountingCNN().eval()
        inputs = torch.randn(7, 3, 16, 16)
        expected = model(inputs).detach()
        model.n_samples_seen = 0

        outputs = _forward_batch(model, inputs, batch_size)

        assert torch.allclose(outputs, expected, atol=1e-6)
        assert model.n_samples_seen == 7 and not outputs.requires_grad


class TestMuFidelity:
    def test_returns_one_correlation_per_sample(self, model, inputs, targets):
        scores = MuFidelity(model, n_perturb=16).evaluate(inputs, targets, torch.randn(2, 8, 8))

        assert scores.shape == (2,)
        assert ((scores >= -1) & (scores <= 1)).all()

    def test_runs_the_model_on_every_perturbation_once(self, targets):
        model = CountingCNN().eval()
        images = torch.randn(2, 3, 16, 16)

        MuFidelity(model, n_perturb=12, batch_size=5).evaluate(
            images, targets, torch.randn(2, 16, 16)
        )

        # One pass for the predictions, then n_perturb masked copies per sample.
        assert model.n_samples_seen == 2 + 2 * 12

    def test_stores_its_settings(self, model):
        metric = MuFidelity(model, n_perturb=7, noise_scale=0.3, grid_size=5, baseline=1.0)
        assert (metric.n_perturb, metric.noise_scale) == (7, 0.3)
        assert (metric.grid_size, metric.baseline, metric.mask_agg_dim) == (5, 1.0, None)


class TestSensitivity:
    def test_an_input_independent_explanation_is_not_sensitive(self, model, inputs, targets):
        def explain(batch, _targets):
            return torch.ones_like(batch)

        assert torch.equal(Sensitivity(model, explain).evaluate(inputs, targets), torch.zeros(2))

    def test_explains_n_iter_perturbed_copies_of_every_sample(self, model, inputs, targets):
        batch_sizes = []

        def explain(batch, _targets):
            batch_sizes.append(len(batch))
            return torch.ones_like(batch)

        Sensitivity(model, explain, n_iter=5).evaluate(inputs, targets)
        assert batch_sizes == [2, 5, 5]

    def test_given_attributions_replace_only_the_first_explanation(self, model, inputs, targets):
        batch_sizes = []

        def explain(batch, _targets):
            batch_sizes.append(len(batch))
            return torch.ones_like(batch)

        Sensitivity(model, explain, n_iter=3).evaluate(inputs, targets, torch.ones_like(inputs))
        assert batch_sizes == [3, 3]

    def test_perturbations_stay_within_epsilon(self, model, inputs, targets):
        seen = []

        def explain(batch, _targets):
            seen.append(batch.clone())
            return torch.ones_like(batch)

        Sensitivity(model, explain, n_iter=4, epsilon=0.05).evaluate(inputs, targets)

        for sample, perturbed in zip(inputs, seen[1:]):
            assert (perturbed - sample).abs().max() <= 0.05 + 1e-6

    def test_is_the_largest_relative_change(self, model, targets):
        # The explanation is the input itself, so the change is the noise.
        inputs = torch.ones(2, 3, 8, 8)
        scores = Sensitivity(model, lambda batch, _: batch, n_iter=6, epsilon=0.1).evaluate(
            inputs, targets
        )
        norm = inputs[0].norm()
        assert ((scores > 0) & (scores <= 0.1 * math.sqrt(3 * 8 * 8) / norm + 1e-6)).all()

    def test_explanations_of_perturbed_inputs_are_postprocessed(self, model, inputs, targets):
        # The given map is pooled over the channels, as an experiment gives it.
        def explain(batch, _targets):
            return torch.ones_like(batch)

        metric = Sensitivity(model, explain).set_postprocessor(lambda attrs: attrs.sum(1))
        scores = metric.evaluate(inputs, targets, torch.full((2, 8, 8), 3.0))

        assert torch.equal(scores, torch.zeros(2))

    def test_its_own_first_explanation_is_postprocessed_as_well(self, model, inputs, targets):
        shapes = []

        def explain(batch, _targets):
            return torch.ones_like(batch)

        def postprocessor(attributions):
            shapes.append(tuple(attributions.shape))
            return attributions.sum(1)

        metric = Sensitivity(model, explain, n_iter=4).set_postprocessor(postprocessor)

        assert torch.equal(metric.evaluate(inputs, targets), torch.zeros(2))
        assert shapes == [(2, 3, 8, 8), (4, 3, 8, 8), (4, 3, 8, 8)]

    def test_warns_when_no_explainer_is_set(self, model, inputs, targets):
        with pytest.warns(UserWarning, match="explainer is not provided"):
            with pytest.raises(TypeError):
                Sensitivity(model).evaluate(inputs, targets, torch.ones_like(inputs))


class TestPixelFlippingHelpers:
    def test_extract_target_probs_picks_one_column_per_row(self):
        probs = torch.tensor([[0.1, 0.9], [0.7, 0.3], [0.5, 0.5]])
        picked = pixel_flipping._extract_target_probs(probs, torch.tensor([1, 0, 1]))
        assert torch.equal(picked, torch.tensor([0.9, 0.7, 0.5]))

    def test_sort_by_order_gathers_along_each_row(self):
        values = torch.tensor([[10, 20, 30], [40, 50, 60]])
        order = torch.tensor([[2, 0, 1], [1, 2, 0]])
        assert torch.equal(
            pixel_flipping._sort_by_order(values, order),
            torch.tensor([[30, 10, 20], [50, 60, 40]]),
        )

    def test_flatten_and_recover_round_trip(self):
        batch = torch.randn(2, 4, 4)
        flat, size = pixel_flipping._flatten_if_not_1d(batch)

        assert flat.shape == (2, 16) and size == batch.shape
        assert torch.equal(pixel_flipping._recover_shape_if_flattened(flat, size), batch)

    def test_flat_inputs_are_left_alone(self):
        batch = torch.randn(2, 5)
        flat, size = pixel_flipping._flatten_if_not_1d(batch)
        assert flat is batch and size == batch.shape
        assert pixel_flipping._recover_shape_if_flattened(flat, size) is batch

    def test_a_pooled_mask_is_repeated_over_the_channels(self):
        mask = torch.tensor([[[1, 0], [0, 1]]])
        matched = pixel_flipping._match_channel_dim_if_pooled(mask, 1, torch.Size([1, 3, 2, 2]))

        assert matched.shape == (1, 3, 2, 2)
        assert all(torch.equal(matched[0, channel], mask[0]) for channel in range(3))

    def test_a_full_size_mask_is_left_alone(self):
        mask = torch.ones(1, 3, 2, 2)
        assert pixel_flipping._match_channel_dim_if_pooled(mask, 1, mask.size()) is mask


class TestPixelFlippingSettings:
    @pytest.mark.parametrize("metric_type", [MoRF, LeRF, AbPC])
    def test_defaults(self, model, metric_type):
        metric = metric_type(model)
        assert (metric.channel_dim, metric.n_steps) == (1, 10)
        assert isinstance(metric.baseline_fn, ZeroBaselineFunction)

    def test_abpc_keeps_its_lower_bound(self, model):
        assert AbPC(model).lb == -1.0 and AbPC(model, lb=0.0).lb == 0.0

    def test_default_probability_and_prediction_functions(self, model):
        metric = MoRF(model)
        logits = torch.tensor([[1.0, 3.0, 2.0]])
        assert torch.allclose(metric.prob_fn(logits), logits.softmax(-1))
        assert metric.pred_fn(logits).item() == 1

    def test_works_when_there_are_fewer_features_than_steps(self):
        model = nn.Sequential(nn.Flatten(), nn.Linear(3 * 2 * 2, 2))
        scores = MoRF(model).evaluate(
            torch.randn(2, 3, 2, 2), torch.tensor([0, 1]), torch.randn(2, 2, 2)
        )
        assert scores.shape == (2,)
