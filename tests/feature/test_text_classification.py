"""Feature tests: explaining a text classifier with
``AutoExplanationForTextClassification``, as in
``tutorials/auto_explanation_imdb_example.py``.

Token ids cannot be differentiated, so explainers attribute to the output of
the embedding layer passed as ``layer`` and the post-processor pools the
embedding dimension away, leaving one value per token.
"""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pnpxai import AutoExplanationForTextClassification
from pnpxai.evaluator.metrics import AbPC, LeRF, MoRF
from pnpxai.explainers.utils.baselines import TokenBaselineFunction
from pnpxai.explainers.utils.feature_masks import NoMask1d
from pnpxai.explainers.utils.postprocess import Identity, L1Norm, PostProcessor
from tests.toy_models import (
    SEQUENCE_LENGTH,
    TinyMaskedTextNet,
    TinyTextNet,
    labelled_loader,
    random_token_ids,
)

RECOMMENDED = [
    "Gradient", "GradientXInput", "IntegratedGradients", "KernelShap", "LRPUniformEpsilon",
    "Lime", "SmoothGrad", "VarGrad",
]
TOKEN_LEVEL = ("KernelShap", "Lime")
EMBEDDING_LEVEL = [name for name in RECOMMENDED if name not in TOKEN_LEVEL]
MASK_TOKEN_ID = 0
EMBEDDING_DIM = 8
DATA_IDS = [0, 1, 2]


def build_experiment(sequence_length=SEQUENCE_LENGTH):
    torch.manual_seed(0)
    model = TinyTextNet(dim=EMBEDDING_DIM).eval()
    loader = labelled_loader(random_token_ids(6, sequence_length), n_classes=2, batch_size=3)
    return AutoExplanationForTextClassification(
        model,
        loader,
        layer=model.embedding,
        mask_token_id=MASK_TOKEN_ID,
        input_extractor=lambda batch: batch[0],
        label_extractor=lambda batch: batch[-1],
        target_extractor=lambda outputs: outputs.argmax(-1),
    )


def explainer_id(experiment, name):
    return [type(explainer).__name__ for explainer in experiment.manager.explainers].index(name)


def metric_id(experiment, metric_type):
    return [type(metric) for metric in experiment.manager.metrics].index(metric_type)


def postprocessor_id(experiment, pooling_type, normalization_type):
    return next(
        index
        for index, postprocessor in enumerate(experiment.manager.postprocessors)
        if isinstance(postprocessor.pooling_fn, pooling_type)
        and isinstance(postprocessor.normalization_fn, normalization_type)
    )


@pytest.fixture
def experiment():
    return build_experiment()


class TestSetup:
    def test_recommends_the_explainers_that_work_on_text(self, experiment):
        assert [type(explainer).__name__ for explainer in experiment.manager.explainers] == (
            RECOMMENDED
        )

    def test_offers_the_pixel_flipping_metrics(self, experiment):
        assert [type(metric) for metric in experiment.manager.metrics] == [MoRF, LeRF, AbPC]

    def test_post_processors_pool_the_embedding_dimension(self, experiment):
        postprocessors = experiment.manager.postprocessors
        assert len(postprocessors) == 20
        assert all(postprocessor.pooling_fn.channel_dim == -1 for postprocessor in postprocessors)

    def test_gives_explainers_the_layer_and_the_text_defaults(self, experiment):
        model = experiment.model
        for name in EMBEDDING_LEVEL:
            explainer = experiment.manager.get_explainer_by_id(explainer_id(experiment, name))
            assert explainer.layer is model.embedding

        for name in TOKEN_LEVEL:
            explainer = experiment.manager.get_explainer_by_id(explainer_id(experiment, name))
            assert isinstance(explainer.feature_mask_fn, NoMask1d)
            assert isinstance(explainer.baseline_fn, TokenBaselineFunction)
            assert explainer.baseline_fn.token_id == MASK_TOKEN_ID

    def test_gives_metrics_the_mask_token_baseline(self, experiment):
        for metric in experiment.manager.metrics:
            assert isinstance(metric.baseline_fn, TokenBaselineFunction)
            assert metric.baseline_fn.token_id == MASK_TOKEN_ID
            assert metric.channel_dim == -1


class TestEmbeddingLevelExplainers:
    @pytest.mark.parametrize("name", EMBEDDING_LEVEL)
    def test_runs_with_every_metric(self, experiment, name):
        pooled = postprocessor_id(experiment, L1Norm, Identity)

        for metric in range(len(experiment.manager.metrics)):
            result = experiment.run_batch(explainer_id(experiment, name), pooled, metric, DATA_IDS)

            assert result["explanation"].shape == (3, SEQUENCE_LENGTH, EMBEDDING_DIM)
            assert result["postprocessed"].shape == (3, SEQUENCE_LENGTH)
            assert result["evaluation"].shape == (3,) and result["evaluation"].isfinite().all()

    def test_every_default_post_processor_gives_one_value_per_token(self, experiment):
        gradient = explainer_id(experiment, "GradientXInput")
        for postprocessor in range(len(experiment.manager.postprocessors)):
            result = experiment.run_batch(gradient, postprocessor, 0, DATA_IDS)
            assert result["postprocessed"].shape == (3, SEQUENCE_LENGTH)
            assert result["postprocessed"].isfinite().all()


class TestTokenLevelExplainers:
    """KernelSHAP and LIME perturb tokens and return one value per token."""

    @pytest.mark.parametrize("name", TOKEN_LEVEL)
    def test_pooling_post_processors_are_rejected(self, experiment, name):
        with pytest.raises(ValueError, match="does not support explainer"):
            experiment.run_batch(explainer_id(experiment, name), 0, 0, DATA_IDS)

    @pytest.mark.parametrize("name", TOKEN_LEVEL)
    def test_run_with_a_post_processor_that_does_not_pool(self, experiment, name):
        unpooled = experiment.manager.add_postprocessor(PostProcessor(Identity(), Identity()))

        result = experiment.run_batch(
            explainer_id(experiment, name), unpooled, metric_id(experiment, AbPC), DATA_IDS
        )

        assert result["explanation"].shape == (3, SEQUENCE_LENGTH)
        assert torch.equal(result["postprocessed"], result["explanation"])
        assert result["evaluation"].shape == (3,) and result["evaluation"].isfinite().all()


class TestOptimize:
    @pytest.mark.parametrize("name", EMBEDDING_LEVEL)
    def test_tunes_embedding_level_explainers(self, experiment, name):
        experiment.predict_batch(DATA_IDS)

        optimized = experiment.optimize(
            data_ids=DATA_IDS,
            explainer_id=explainer_id(experiment, name),
            metric_id=metric_id(experiment, AbPC),
            direction="maximize",
            sampler="random",
            n_trials=3,
            seed=0,
        )

        assert len(optimized.study.trials) == 3
        assert "postprocessor.pooling_fn.method" in optimized.study.best_params

    @pytest.mark.parametrize("name", TOKEN_LEVEL)
    def test_tunes_token_level_explainers_without_pooling(self, experiment, name):
        # As the tutorial does for KernelShap. Identity normalization keeps
        # the search away from min-max scaling of a flat map.
        experiment.predict_batch(DATA_IDS)

        optimized = experiment.optimize(
            data_ids=DATA_IDS,
            explainer_id=explainer_id(experiment, name),
            metric_id=metric_id(experiment, AbPC),
            direction="maximize",
            sampler="grid",
            search_space={
                "explainer.n_samples": [20, 30],
                "explainer.baseline_fn.method": ["token"],
                "explainer.feature_mask_fn.method": ["no_mask_1d"],
                "postprocessor.normalization_fn.method": ["identity"],
            },
        )

        assert len(optimized.study.trials) == 2
        assert isinstance(optimized.postprocessor.pooling_fn, Identity)
        assert optimized.explainer.n_samples in (20, 30)


class TestAdditionalForwardArguments:
    """A BERT-style model takes an attention mask next to the token ids."""

    @pytest.fixture
    def experiment(self):
        torch.manual_seed(0)
        model = TinyMaskedTextNet(dim=EMBEDDING_DIM).eval()
        input_ids = random_token_ids(6)
        attention_mask = torch.ones(6, SEQUENCE_LENGTH)
        attention_mask[:, -2:] = 0
        labels = torch.arange(6) % 2

        def collate(batch):
            ids, mask, label = (torch.stack(column) for column in zip(*batch))
            return (ids, mask), label

        loader = DataLoader(
            TensorDataset(input_ids, attention_mask, labels), batch_size=3, collate_fn=collate
        )
        return AutoExplanationForTextClassification(
            model,
            loader,
            layer=model.embedding,
            mask_token_id=MASK_TOKEN_ID,
            input_extractor=lambda batch: batch[0],
            forward_arg_extractor=lambda inputs: inputs[0],
            additional_forward_arg_extractor=lambda inputs: inputs[1:],
            label_extractor=lambda batch: batch[-1],
            target_extractor=lambda outputs: outputs.argmax(-1),
        )

    @pytest.mark.parametrize("name", EMBEDDING_LEVEL)
    def test_explainers_attribute_to_the_tokens_only(self, experiment, name):
        result = experiment.run_batch(
            explainer_id(experiment, name),
            postprocessor_id(experiment, L1Norm, Identity),
            metric_id(experiment, AbPC),
            DATA_IDS,
        )

        assert result["explanation"].shape == (3, SEQUENCE_LENGTH, EMBEDDING_DIM)
        assert result["postprocessed"].shape == (3, SEQUENCE_LENGTH)
        assert result["evaluation"].isfinite().all()


class TestShortSequences:
    @pytest.mark.xfail(
        strict=True,
        raises=RuntimeError,
        reason="Known defect: the pixel-flipping metrics fail on sequences with fewer "
        "tokens than n_steps - 2, which is 8 with the default ten steps.",
    )
    def test_a_seven_token_sequence_can_be_evaluated(self):
        experiment = build_experiment(sequence_length=7)
        result = experiment.run_batch(
            explainer_id(experiment, "Gradient"),
            postprocessor_id(experiment, L1Norm, Identity),
            metric_id(experiment, AbPC),
            DATA_IDS,
        )
        assert result["evaluation"].shape == (3,)

    def test_an_eight_token_sequence_can_be_evaluated(self):
        experiment = build_experiment(sequence_length=8)
        result = experiment.run_batch(
            explainer_id(experiment, "Gradient"),
            postprocessor_id(experiment, L1Norm, Identity),
            metric_id(experiment, AbPC),
            DATA_IDS,
        )
        assert result["evaluation"].shape == (3,) and result["evaluation"].isfinite().all()
