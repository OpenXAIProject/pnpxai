"""Integration tests: metrics scoring real explanations of a model.

A linear model is used because its faithful explanation is known: the
contribution of each input is weight times input. A metric that measures
faithfulness has to rate that explanation above noise, and has to reverse
its verdict when the explanation is negated.
"""

import pytest
import torch

from pnpxai.evaluator.metrics import AbPC, Complexity, LeRF, MoRF, MuFidelity, Sensitivity
from pnpxai.evaluator.metrics.pixel_flipping import PixelFlipping
from pnpxai.explainers import Gradient, GradientXInput
from pnpxai.explainers.utils.baselines import MeanBaselineFunction
from tests.toy_models import (
    SEQUENCE_LENGTH,
    ToyVQA,
    linear_classifier,
    quadrant_images,
    random_token_ids,
)

SHAPE = (3, 8, 8)
N_STEPS = 8


@pytest.fixture
def model():
    torch.manual_seed(0)
    return linear_classifier(SHAPE).eval()


@pytest.fixture
def inputs():
    return torch.randn(4, *SHAPE)


@pytest.fixture
def targets(model, inputs):
    return model(inputs).argmax(-1)


@pytest.fixture
def faithful(model, inputs, targets):
    """The exact contribution of every input value, pooled over channels."""
    return GradientXInput(model).attribute(inputs, targets).detach().sum(1)


def target_probability(model, inputs, targets):
    return model(inputs).softmax(-1)[torch.arange(len(inputs)), targets].detach()


def logits(outputs):
    """Used as ``prob_fn`` to read the curves in logits, where the model is linear."""
    return outputs


class TestPixelFlippingCurve:
    def test_returns_probabilities_and_predictions_for_every_step(
        self, model, inputs, targets, faithful
    ):
        curve = PixelFlipping(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)

        assert set(curve) == {"probs", "preds"}
        assert curve["probs"].shape == curve["preds"].shape == (4, N_STEPS)

    def test_starts_at_the_model_s_own_probability(self, model, inputs, targets, faithful):
        curve = PixelFlipping(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)

        assert torch.allclose(curve["probs"][:, 0], target_probability(model, inputs, targets))
        assert torch.equal(curve["preds"][:, 0], targets)

    @pytest.mark.parametrize("descending", [True, False])
    def test_ends_at_the_probability_of_the_baseline(
        self, model, inputs, targets, faithful, descending
    ):
        curve = PixelFlipping(model, n_steps=N_STEPS).evaluate(
            inputs, targets, faithful, None, descending
        )
        baseline_probability = target_probability(model, torch.zeros_like(inputs), targets)

        assert torch.allclose(curve["probs"][:, -1], baseline_probability, atol=1e-6)

    def test_uses_the_given_baseline_function(self, model, inputs, targets, faithful):
        baseline_fn = MeanBaselineFunction(dim=1)
        curve = PixelFlipping(model, n_steps=N_STEPS, baseline_fn=baseline_fn).evaluate(
            inputs, targets, faithful
        )
        baseline_probability = target_probability(model, baseline_fn(inputs), targets)

        assert torch.allclose(curve["probs"][:, -1], baseline_probability, atol=1e-6)

    def test_removing_the_most_relevant_inputs_first_lowers_the_output_fastest(
        self, model, inputs, targets, faithful
    ):
        # In logits the model is linear, so removing the k largest contributions
        # always leaves less than removing the k smallest.
        metric = PixelFlipping(model, n_steps=N_STEPS, prob_fn=logits)
        most_relevant_first = metric.evaluate(inputs, targets, faithful, None, True)["probs"]
        least_relevant_first = metric.evaluate(inputs, targets, faithful, None, False)["probs"]

        assert torch.allclose(most_relevant_first[:, [0, -1]], least_relevant_first[:, [0, -1]])
        assert (most_relevant_first[:, 1:-1] < least_relevant_first[:, 1:-1]).all()

    def test_does_not_change_the_inputs(self, model, inputs, targets, faithful):
        before = inputs.clone()
        PixelFlipping(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)
        assert torch.equal(inputs, before)


class TestPixelFlippingScores:
    def test_morf_and_lerf_are_the_mean_heights_of_their_curves(
        self, model, inputs, targets, faithful
    ):
        curve = PixelFlipping(model, n_steps=N_STEPS)
        descending = curve.evaluate(inputs, targets, faithful, None, True)["probs"]
        ascending = curve.evaluate(inputs, targets, faithful, None, False)["probs"]

        morf = MoRF(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)
        lerf = LeRF(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)

        assert torch.allclose(morf, descending.mean(-1))
        assert torch.allclose(lerf, ascending.mean(-1))

    def test_abpc_is_the_area_between_the_two_curves(self, model, inputs, targets, faithful):
        morf = MoRF(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)
        lerf = LeRF(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)
        abpc = AbPC(model, n_steps=N_STEPS).evaluate(inputs, targets, faithful)

        assert abpc.shape == (4,)
        assert torch.allclose(abpc, lerf - morf, atol=1e-6)

    def test_a_faithful_explanation_scores_far_above_noise(
        self, model, inputs, targets, faithful
    ):
        metric = AbPC(model, n_steps=N_STEPS)
        faithful_score = metric.evaluate(inputs, targets, faithful).mean()
        noise_scores = torch.stack(
            [metric.evaluate(inputs, targets, torch.randn(4, 8, 8)).mean() for _ in range(20)]
        )

        assert faithful_score > 0.2
        assert noise_scores.mean().abs() < 0.1
        assert faithful_score > noise_scores.max()

    def test_negating_the_explanation_negates_abpc(self, model, inputs, targets, faithful):
        metric = AbPC(model, n_steps=N_STEPS)
        assert torch.allclose(
            metric.evaluate(inputs, targets, -faithful),
            -metric.evaluate(inputs, targets, faithful),
            atol=1e-6,
        )

    def test_the_lower_bound_clips_negative_areas(self, model, inputs, targets, faithful):
        # A negated explanation puts the MoRF curve above the LeRF curve at
        # every step (in logits), so nothing is left after clipping at zero.
        unclipped = AbPC(model, n_steps=N_STEPS, prob_fn=logits, lb=-1e9)
        clipped = AbPC(model, n_steps=N_STEPS, prob_fn=logits, lb=0.0)

        assert (unclipped.evaluate(inputs, targets, -faithful) < 0).all()
        assert torch.equal(clipped.evaluate(inputs, targets, -faithful), torch.zeros(4))

    def test_return_pf_also_returns_both_curves(self, model, inputs, targets, faithful):
        abpc, descending, ascending = AbPC(model, n_steps=N_STEPS).evaluate(
            inputs, targets, faithful, return_pf=True
        )

        assert abpc.shape == (4,)
        assert descending["probs"].shape == ascending["probs"].shape == (4, N_STEPS)

    def test_maps_with_a_channel_dimension_are_accepted(self, model, inputs, targets):
        per_channel = GradientXInput(model).attribute(inputs, targets).detach()
        assert MoRF(model, n_steps=N_STEPS).evaluate(inputs, targets, per_channel).shape == (4,)

    def test_the_number_of_steps_sets_the_resolution_of_the_curve(
        self, model, inputs, targets, faithful
    ):
        for n_steps in (4, 16):
            curve = PixelFlipping(model, n_steps=n_steps).evaluate(inputs, targets, faithful)
            assert curve["probs"].shape == (4, n_steps)


class TestMuFidelity:
    def evaluate(self, model, inputs, targets, attributions, seed=0):
        torch.manual_seed(seed)
        return MuFidelity(model, n_perturb=64).evaluate(inputs, targets, attributions)

    def test_a_faithful_explanation_correlates_strongly(self, model, inputs, targets, faithful):
        assert (self.evaluate(model, inputs, targets, faithful) > 0.8).all()

    def test_noise_correlates_weakly(self, model, inputs, targets):
        scores = self.evaluate(model, inputs, targets, torch.randn(4, 8, 8))
        assert (scores.abs() < 0.6).all()

    def test_negating_the_explanation_negates_the_correlation(
        self, model, inputs, targets, faithful
    ):
        assert torch.allclose(
            self.evaluate(model, inputs, targets, -faithful),
            -self.evaluate(model, inputs, targets, faithful),
        )

    def test_pooled_and_per_channel_maps_agree(self, model, inputs, targets, faithful):
        per_channel = GradientXInput(model).attribute(inputs, targets).detach()
        assert torch.allclose(
            self.evaluate(model, inputs, targets, per_channel),
            self.evaluate(model, inputs, targets, faithful),
        )

    def test_is_reproducible_under_a_fixed_seed(self, model, inputs, targets, faithful):
        first = self.evaluate(model, inputs, targets, faithful, seed=3)
        second = self.evaluate(model, inputs, targets, faithful, seed=3)
        other = self.evaluate(model, inputs, targets, faithful, seed=4)

        assert torch.equal(first, second) and not torch.equal(first, other)

    def test_explains_the_inputs_itself_when_no_map_is_given(self, model, inputs, targets):
        explainer = GradientXInput(model)
        torch.manual_seed(0)
        from_explainer = MuFidelity(model, explainer, n_perturb=64).evaluate(inputs, targets)

        given = explainer.attribute(inputs, targets).detach()
        assert torch.allclose(from_explainer, self.evaluate(model, inputs, targets, given))


class TestSensitivity:
    def test_the_gradient_of_a_linear_model_is_not_sensitive(self, model, inputs, targets):
        scores = Sensitivity(model, Gradient(model)).evaluate(inputs, targets)
        assert torch.equal(scores, torch.zeros(4))

    def test_gradient_times_input_changes_with_the_input(self, model, inputs, targets):
        scores = Sensitivity(model, GradientXInput(model), epsilon=0.1).evaluate(inputs, targets)
        assert (scores > 0).all() and scores.isfinite().all()

    def test_a_larger_perturbation_changes_the_explanation_more(self, model, inputs, targets):
        explainer = GradientXInput(model)
        torch.manual_seed(0)
        small = Sensitivity(model, explainer, epsilon=0.01).evaluate(inputs, targets)
        torch.manual_seed(0)
        large = Sensitivity(model, explainer, epsilon=0.5).evaluate(inputs, targets)

        assert (large > small).all()


class TestComplexity:
    def test_a_sparse_map_is_simpler_than_a_dense_one(self, model, inputs, targets):
        sparse = torch.zeros(4, 8, 8)
        sparse[:, 0, 0] = 1.0
        dense = torch.rand(4, 8, 8)

        metric = Complexity(model)
        assert (
            metric.evaluate(inputs, targets, sparse) < metric.evaluate(inputs, targets, dense)
        ).all()

    def test_scores_the_explainer_s_map_when_none_is_given(self, model, inputs, targets):
        explainer = Gradient(model)
        given = explainer.attribute(inputs, targets)

        assert torch.equal(
            Complexity(model, explainer).evaluate(inputs, targets),
            Complexity(model).evaluate(inputs, targets, given),
        )


class TestTwoInputModel:
    """A model of an image and a question. Every metric returns a pair of
    scores: one for the map of the image and one for the map of the question.

    The question branch of the model is linear in the token embeddings, so the
    effect of replacing a token by the mask token is known exactly.
    """

    MASK_TOKEN = 0

    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        return ToyVQA().eval()

    @pytest.fixture
    def inputs(self):
        return quadrant_images(4), random_token_ids(4)

    @pytest.fixture
    def targets(self, model, inputs):
        return model(*inputs).argmax(-1)

    @pytest.fixture
    def explainer(self, model):
        return GradientXInput(
            model,
            layer=["pixel_values", model.embedding],
            forward_arg_extractor=lambda inputs: inputs[:2],
        )

    @pytest.fixture
    def image_map(self, explainer, inputs, targets):
        return explainer.attribute(inputs, targets)[0].detach().sum(1)

    @pytest.fixture
    def token_effects(self, model, inputs, targets):
        """How much each token adds to the target logit, compared to the mask token."""
        _, token_ids = inputs
        embeddings = model.embedding(token_ids) - model.embedding.weight[self.MASK_TOKEN]
        question_weights = model.fc.weight[targets][:, -embeddings.shape[-1]:]
        return ((embeddings * question_weights[:, None]).sum(-1) / SEQUENCE_LENGTH).detach()

    def mu_fidelity(self, model, inputs, targets, maps):
        torch.manual_seed(0)
        metric = MuFidelity(model, n_perturb=64, baseline=(0.0, self.MASK_TOKEN))
        return metric.evaluate(inputs, targets, maps)

    def test_mu_fidelity_of_the_exact_token_effects_is_one(
        self, model, inputs, targets, image_map, token_effects
    ):
        image_scores, token_scores = self.mu_fidelity(
            model, inputs, targets, (image_map, token_effects)
        )

        # Rounding can swap the ranks of two perturbations that mask the same tokens.
        assert (token_scores > 0.999).all()
        assert (image_scores > 0.7).all()

    def test_mu_fidelity_reverses_for_negated_maps(
        self, model, inputs, targets, image_map, token_effects
    ):
        scores = self.mu_fidelity(model, inputs, targets, (image_map, token_effects))
        negated = self.mu_fidelity(model, inputs, targets, (-image_map, -token_effects))

        for score, negated_score in zip(scores, negated):
            assert torch.allclose(negated_score, -score)

    def test_mu_fidelity_scores_each_map_on_its_own(
        self, model, inputs, targets, image_map, token_effects
    ):
        noise = torch.randn(4, SEQUENCE_LENGTH)

        image_scores, _ = self.mu_fidelity(model, inputs, targets, (image_map, token_effects))
        same_image_scores, token_scores = self.mu_fidelity(
            model, inputs, targets, (image_map, noise)
        )

        assert torch.equal(same_image_scores, image_scores)
        assert (token_scores.abs() < 0.7).all()

    def test_sensitivity_follows_the_perturbed_image(self, model, explainer, inputs, targets):
        # The noise is added to the image. The map of the question does not
        # depend on the image in this model, the map of the image does.
        image_scores, token_scores = Sensitivity(model, explainer, n_iter=4).evaluate(
            inputs, targets
        )

        assert (image_scores > 0).all() and image_scores.isfinite().all()
        assert torch.equal(token_scores, torch.zeros(4))

    def test_complexity_scores_each_map_separately(
        self, model, inputs, targets, image_map, token_effects
    ):
        metric = Complexity(model)

        image_scores, token_scores = metric.evaluate(inputs, targets, (image_map, token_effects))

        assert torch.equal(image_scores, metric.evaluate(inputs, targets, image_map))
        assert torch.equal(token_scores, metric.evaluate(inputs, targets, token_effects))


@pytest.mark.parametrize(
    "metric_type", [MuFidelity, AbPC, MoRF, LeRF, Sensitivity, Complexity], ids=lambda m: m.__name__
)
def test_every_metric_returns_one_finite_score_per_sample(metric_type, model, inputs, targets):
    explainer = GradientXInput(model)
    attributions = explainer.attribute(inputs, targets).detach()

    scores = metric_type(model, explainer).evaluate(inputs, targets, attributions)

    assert scores.shape == (4,) and scores.isfinite().all()
