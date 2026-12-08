"""Feature tests: explaining a two-input model with
``AutoExplanationForVisualQuestionAnswering``, as in
``tutorials/auto_explanation_vqa_example.py``.

The model takes an image and a question. Every explanation, post-processed
map and score comes as a pair: one entry for the image and one for the
question.
"""

import pytest
import torch

from pnpxai import AutoExplanationForVisualQuestionAnswering
from pnpxai.core.modality import ImageModality, TextModality
from pnpxai.evaluator.metrics import AbPC, Complexity, MuFidelity, Sensitivity
from pnpxai.explainers.utils.postprocess import Identity, L1Norm
from tests.toy_models import (
    SEQUENCE_LENGTH,
    ToyVQA,
    labelled_loader,
    quadrant_images,
    random_token_ids,
)

RECOMMENDED = [
    "Gradient", "GradientXInput", "IntegratedGradients", "KernelShap", "LRPEpsilonAlpha2Beta1",
    "LRPEpsilonGammaBox", "LRPEpsilonPlus", "LRPUniformEpsilon", "Lime", "SmoothGrad", "VarGrad",
]
EMBEDDING_LEVEL = [name for name in RECOMMENDED if name not in ("KernelShap", "Lime")]
DATA_IDS = [0, 1]


def explainer_id(experiment, name):
    return [type(explainer).__name__ for explainer in experiment.manager.explainers].index(name)


def metric_id(experiment, metric_type):
    return [type(metric) for metric in experiment.manager.metrics].index(metric_type)


def unnormalized_l1_pair(experiment):
    """Id of the pair of post-processors that pool with L1 and do not rescale."""

    def matches(postprocessor):
        return isinstance(postprocessor.pooling_fn, L1Norm) and isinstance(
            postprocessor.normalization_fn, Identity
        )

    return next(
        index
        for index, pair in enumerate(experiment.manager.postprocessors)
        if all(matches(postprocessor) for postprocessor in pair)
    )


def make_experiment(mask_token_id=0):
    torch.manual_seed(0)
    model = ToyVQA().eval()
    loader = labelled_loader(
        quadrant_images(6), random_token_ids(6), n_classes=3, batch_size=3
    )
    return AutoExplanationForVisualQuestionAnswering(
        model,
        loader,
        layer=["pixel_values", model.embedding],
        mask_token_id=mask_token_id,
        input_extractor=lambda batch: tuple(batch[:-1]),
        forward_arg_extractor=lambda inputs: inputs[:2],
        label_extractor=lambda batch: batch[-1],
        target_extractor=lambda outputs: outputs.argmax(-1),
    )


@pytest.fixture
def experiment():
    return make_experiment()


class TestSetup:
    def test_uses_an_image_and_a_text_modality(self, experiment):
        image_modality, text_modality = experiment.modality
        assert isinstance(image_modality, ImageModality)
        assert isinstance(text_modality, TextModality)

    def test_recommends_what_both_modalities_offer(self, experiment):
        assert [type(explainer).__name__ for explainer in experiment.manager.explainers] == (
            RECOMMENDED
        )

    def test_offers_the_four_default_metrics(self, experiment):
        assert [type(metric) for metric in experiment.manager.metrics] == [
            MuFidelity, AbPC, Sensitivity, Complexity,
        ]

    def test_mu_fidelity_masks_pixels_with_zero_and_tokens_with_the_mask_token(self):
        experiment = make_experiment(mask_token_id=7)
        mu_fidelity = experiment.manager.get_metric_by_id(metric_id(experiment, MuFidelity))

        assert mu_fidelity.baseline == (0.0, 7)

    def test_pairs_every_image_post_processor_with_every_text_one(self, experiment):
        postprocessors = experiment.manager.postprocessors
        assert len(postprocessors) == 20 * 20
        assert all(len(pair) == 2 for pair in postprocessors)


class TestExplainAndEvaluate:
    @pytest.mark.parametrize("name", EMBEDDING_LEVEL)
    def test_abpc_scores_the_image_and_the_question_separately(self, experiment, name):
        result = experiment.run_batch(
            explainer_id(experiment, name),
            unnormalized_l1_pair(experiment),
            metric_id(experiment, AbPC),
            DATA_IDS,
        )

        image_map, question_map = result["explanation"]
        assert image_map.shape == (2, 3, 16, 16)
        assert question_map.shape == (2, SEQUENCE_LENGTH, 4)

        pooled_image, pooled_question = result["postprocessed"]
        assert pooled_image.shape == (2, 16, 16)
        assert pooled_question.shape == (2, SEQUENCE_LENGTH)

        image_score, question_score = result["evaluation"]
        assert image_score.shape == question_score.shape == (2,)
        assert image_score.isfinite().all() and question_score.isfinite().all()

    @pytest.mark.parametrize("name", ["KernelShap", "Lime"])
    def test_token_level_explainers_reject_pooling_of_the_question(self, experiment, name):
        with pytest.raises(ValueError, match="does not support explainer"):
            experiment.run_batch(
                explainer_id(experiment, name), 0, metric_id(experiment, AbPC), DATA_IDS
            )

    @pytest.mark.parametrize("metric_type", [MuFidelity, Sensitivity, Complexity])
    def test_the_other_default_metrics_score_both_maps_as_well(self, experiment, metric_type):
        result = experiment.run_batch(
            explainer_id(experiment, "Gradient"),
            unnormalized_l1_pair(experiment),
            metric_id(experiment, metric_type),
            DATA_IDS,
        )

        image_score, question_score = result["evaluation"]
        assert image_score.shape == question_score.shape == (2,)
        assert image_score.isfinite().all() and question_score.isfinite().all()


class TestOptimize:
    def optimize(self, experiment, data_ids):
        experiment.predict_batch(data_ids)
        return experiment.optimize(
            data_ids=data_ids,
            explainer_id=explainer_id(experiment, "IntegratedGradients"),
            metric_id=metric_id(experiment, AbPC),
            direction="maximize",
            sampler="random",
            n_trials=2,
            seed=0,
        )

    def test_tunes_an_explainer_on_one_sample(self, experiment):
        # The tutorial tunes on a single sample.
        optimized = self.optimize(experiment, [0])

        assert len(optimized.study.trials) == 2
        assert len(optimized.postprocessor) == 2
        # Every tuned function is named after the modality it belongs to.
        assert {
            "explainer.baseline_fn.ImageModality.method",
            "explainer.baseline_fn.TextModality.method",
            "postprocessor.ImageModality.pooling_fn.method",
            "postprocessor.TextModality.pooling_fn.method",
        } <= set(optimized.study.best_params)

    def test_tunes_an_explainer_on_several_samples(self, experiment):
        optimized = self.optimize(experiment, DATA_IDS)
        assert len(optimized.study.trials) == 2
