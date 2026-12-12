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


class _ImageAndTokens(nn.Module):
    """A model of an image and a sequence of token ids that records its calls."""

    N_TOKENS = 10

    def __init__(self):
        super().__init__()
        self.image_head = nn.Linear(3 * 8 * 8, 3)
        self.embedding = nn.Embedding(self.N_TOKENS, 3)
        self.calls = []

    def forward(self, images, token_ids):
        self.calls.append((images.clone(), token_ids.clone()))
        return self.image_head(images.flatten(1)) + self.embedding(token_ids).sum(1)


@pytest.fixture
def two_input_model():
    return _ImageAndTokens().eval()


@pytest.fixture
def token_ids():
    # Token 0 and token 9 are left out: the tests mask with them.
    return torch.randint(1, 9, (2, 6))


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

    def test_scores_one_dimensional_maps(self, model):
        # One value per token, for example.
        attributions = torch.stack([torch.ones(8), torch.arange(8.0)])
        scores = self.evaluate(model, attributions, n_bins=8)

        assert scores[0].item() == 0.0
        assert scores[1].item() == pytest.approx(math.log(8))

    def test_rejects_maps_with_more_than_three_dimensions(self, model):
        with pytest.raises(AssertionError):
            self.evaluate(model, torch.ones(2, 3, 4, 8, 8))

    def test_scores_every_map_of_a_tuple(self, model, inputs, targets):
        image_map, token_map = torch.rand(2, 8, 8), torch.rand(2, 6)
        metric = Complexity(model)

        image_scores, token_scores = metric.evaluate(inputs, targets, (image_map, token_map))

        assert torch.equal(image_scores, metric.evaluate(inputs, targets, image_map))
        assert torch.equal(token_scores, metric.evaluate(inputs, targets, token_map))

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

    def test_passes_every_tensor_of_a_tuple_to_the_model(self, two_input_model):
        images, token_ids = torch.randn(5, 3, 8, 8), torch.randint(0, 10, (5, 6))
        expected = two_input_model(images, token_ids).detach()
        two_input_model.calls.clear()

        outputs = _forward_batch(two_input_model, (images, token_ids), batch_size=2)

        assert torch.allclose(outputs, expected, atol=1e-6)
        assert [len(batch) for batch, _ in two_input_model.calls] == [2, 2, 1]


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


class TestMuFidelityOnTwoInputs:
    """Each input is masked in turn, and gets its own correlation."""

    N_PERTURB = 16

    def evaluate(self, model, inputs, token_ids, targets, baseline=0.0):
        maps = (torch.randn(2, 8, 8), torch.randn(2, 6))
        metric = MuFidelity(model, n_perturb=self.N_PERTURB, baseline=baseline)
        scores = metric.evaluate((inputs, token_ids), targets, maps)
        # The first call is the prediction, then one call per sample and input.
        _, image_0, image_1, tokens_0, tokens_1 = model.calls
        return scores, (image_0, image_1), (tokens_0, tokens_1)

    def test_returns_one_correlation_per_input_and_sample(
        self, two_input_model, inputs, token_ids, targets
    ):
        (image_scores, token_scores), _, _ = self.evaluate(
            two_input_model, inputs, token_ids, targets
        )

        assert image_scores.shape == token_scores.shape == (2,)
        assert ((image_scores.abs() <= 1) & (token_scores.abs() <= 1)).all()

    def test_the_tokens_stay_as_they_are_while_the_image_is_masked(
        self, two_input_model, inputs, token_ids, targets
    ):
        _, image_calls, _ = self.evaluate(two_input_model, inputs, token_ids, targets)

        for sample, (images, tokens) in enumerate(image_calls):
            assert torch.equal(tokens, token_ids[sample].expand(self.N_PERTURB, -1))
            assert not torch.equal(images, inputs[sample].expand(self.N_PERTURB, -1, -1, -1))

    def test_the_image_stays_as_it_is_while_the_tokens_are_masked(
        self, two_input_model, inputs, token_ids, targets
    ):
        _, _, token_calls = self.evaluate(two_input_model, inputs, token_ids, targets)

        for sample, (images, tokens) in enumerate(token_calls):
            assert torch.equal(images, inputs[sample].expand(self.N_PERTURB, -1, -1, -1))
            assert not torch.equal(tokens, token_ids[sample].expand(self.N_PERTURB, -1))

    def test_masked_tokens_are_replaced_by_the_baseline_of_the_tokens(
        self, two_input_model, inputs, token_ids, targets
    ):
        _, _, token_calls = self.evaluate(
            two_input_model, inputs, token_ids, targets, baseline=(0.0, 9)
        )

        for sample, (_, tokens) in enumerate(token_calls):
            original = token_ids[sample].expand(self.N_PERTURB, -1)
            assert tokens.dtype == token_ids.dtype
            assert ((tokens == original) | (tokens == 9)).all() and (tokens == 9).any()

    def test_one_baseline_is_shared_by_the_inputs(
        self, two_input_model, inputs, token_ids, targets
    ):
        _, _, token_calls = self.evaluate(two_input_model, inputs, token_ids, targets)

        for sample, (_, tokens) in enumerate(token_calls):
            original = token_ids[sample].expand(self.N_PERTURB, -1)
            assert ((tokens == original) | (tokens == 0)).all() and (tokens == 0).any()

    def test_maps_of_token_embeddings_are_masked_token_by_token(
        self, two_input_model, inputs, token_ids, targets
    ):
        per_dimension = torch.randn(2, 6, 3)
        maps = (torch.randn(2, 8, 8), per_dimension)

        torch.manual_seed(0)
        _, unpooled = MuFidelity(two_input_model, n_perturb=self.N_PERTURB).evaluate(
            (inputs, token_ids), targets, maps
        )
        torch.manual_seed(0)
        _, pooled = MuFidelity(two_input_model, n_perturb=self.N_PERTURB).evaluate(
            (inputs, token_ids), targets, (maps[0], per_dimension.sum(-1))
        )

        assert torch.allclose(unpooled, pooled)

    def test_needs_a_map_for_every_input(self, two_input_model, inputs, token_ids, targets):
        with pytest.raises(AssertionError, match="every explained input"):
            MuFidelity(two_input_model).evaluate(
                (inputs, token_ids), targets, torch.randn(2, 8, 8)
            )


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

    def test_a_map_of_zeros_that_stays_zero_is_not_sensitive(self, model, inputs, targets):
        def explain(batch, _targets):
            return torch.zeros_like(batch)

        assert torch.equal(Sensitivity(model, explain).evaluate(inputs, targets), torch.zeros(2))

    def test_the_change_of_a_map_of_zeros_is_taken_as_it_is(self, model, inputs, targets):
        # There is no norm to divide by. Every value changes from 0 to 2.
        def explain(batch, _targets):
            return torch.full_like(batch, 2.0)

        scores = Sensitivity(model, explain, n_iter=3).evaluate(
            inputs, targets, torch.zeros_like(inputs)
        )

        assert torch.allclose(scores, torch.full((2,), 2.0 * math.sqrt(inputs[0].numel())))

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

    def test_two_inputs_get_one_score_each(self, model, inputs, token_ids, targets):
        # The image map follows the image, the token map does not depend on it.
        def explain(batch, _targets):
            images, tokens = batch
            return images, torch.ones(tokens.shape)

        image_scores, token_scores = Sensitivity(model, explain, n_iter=3).evaluate(
            (inputs, token_ids), targets
        )

        assert image_scores.shape == (2,) and (image_scores > 0).all()
        assert torch.equal(token_scores, torch.zeros(2))

    def test_discrete_inputs_are_not_perturbed(self, model, inputs, token_ids, targets):
        seen = []

        def explain(batch, _targets):
            seen.append(batch)
            return torch.ones_like(batch[0])

        Sensitivity(model, explain, n_iter=3, epsilon=0.05).evaluate((inputs, token_ids), targets)

        for sample, (images, tokens) in enumerate(seen[1:]):
            assert torch.equal(tokens, token_ids[sample].expand(3, -1))
            assert 0 < (images - inputs[sample]).abs().max() <= 0.05 + 1e-6

    def test_every_map_is_postprocessed_by_its_own_postprocessor(
        self, model, inputs, token_ids, targets
    ):
        def explain(batch, _targets):
            images, tokens = batch
            return torch.ones_like(images), torch.ones(*tokens.shape, 4)

        metric = Sensitivity(model, explain).set_postprocessor(
            (lambda attrs: attrs.sum(1), lambda attrs: attrs.sum(-1))
        )
        pooled_maps = (torch.full((2, 8, 8), 3.0), torch.full((2, 6), 4.0))

        image_scores, token_scores = metric.evaluate((inputs, token_ids), targets, pooled_maps)

        assert torch.equal(image_scores, torch.zeros(2))
        assert torch.equal(token_scores, torch.zeros(2))

    def test_needs_a_floating_point_input_to_perturb(self, model, token_ids, targets):
        def explain(batch, _targets):
            return torch.ones(batch.shape)

        with pytest.raises(ValueError, match="no floating point input"):
            Sensitivity(model, explain).evaluate(token_ids, targets)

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
