"""Feature tests: explaining an image classifier with
``AutoExplanationForImageClassification``, as in the README and
``tutorials/auto_explanation_imagenet_example.py``.

The workflow: build the experiment from a model and a data loader, look at
what was recommended, explain and evaluate with ``run_batch``, and tune an
explainer with ``optimize``.
"""

import pytest
import torch

from pnpxai import AutoExplanationForImageClassification
from pnpxai.core.detector.types import Attention, Convolution, Linear
from pnpxai.evaluator.metrics import AbPC, Complexity, MuFidelity, Sensitivity
from pnpxai.evaluator.optimizer.types import OptimizationOutput
from pnpxai.explainers.utils.baselines import ZeroBaselineFunction
from pnpxai.explainers.utils.feature_masks import Felzenszwalb
from pnpxai.explainers.utils.postprocess import Identity, PostProcessor, SumAbs
from tests.toy_models import CheckingCNN, SmallCNN, TinyViT, labelled_loader, quadrant_images

RECOMMENDED_FOR_CNN = [
    "AE", "GradCam", "Gradient", "GradientXInput", "GuidedGradCam", "IntegratedGradients",
    "KernelShap", "LRPEpsilonAlpha2Beta1", "LRPEpsilonGammaBox", "LRPEpsilonPlus",
    "LRPUniformEpsilon", "Lime", "RAP", "SmoothGrad", "UCAG", "VarGrad",
]
# LIME and KernelSHAP fit a surrogate on random samples; on a tiny model a
# map can come out flat, which leaves correlation-based scores undefined.
SAMPLING_BASED = ("KernelShap", "Lime")
DATA_IDS = [0, 1, 2, 3]


def build_experiment(model, loader, **kwargs):
    return AutoExplanationForImageClassification(
        model,
        loader,
        input_extractor=lambda batch: batch[0],
        label_extractor=lambda batch: batch[-1],
        target_extractor=lambda outputs: outputs.argmax(-1),
        **kwargs,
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
def model():
    torch.manual_seed(0)
    return SmallCNN().eval()


@pytest.fixture
def images():
    return quadrant_images(8)


@pytest.fixture
def loader(images):
    return labelled_loader(images, n_classes=3, batch_size=4)


@pytest.fixture
def experiment(model, loader):
    return build_experiment(model, loader)


class TestSetup:
    def test_recommends_explainers_for_the_detected_architecture(self, experiment):
        assert experiment.recommended.detected_architectures == {Convolution, Linear}
        assert [
            type(explainer).__name__ for explainer in experiment.manager.explainers
        ] == RECOMMENDED_FOR_CNN

    def test_every_explainer_is_bound_to_the_model(self, experiment, model):
        assert all(explainer.model is model for explainer in experiment.manager.explainers)

    def test_offers_every_pooling_and_normalization_as_a_post_processor(self, experiment):
        postprocessors = experiment.manager.postprocessors
        assert len(postprocessors) == 20
        assert all(isinstance(postprocessor, PostProcessor) for postprocessor in postprocessors)

    def test_offers_the_four_default_metrics(self, experiment):
        assert [type(metric) for metric in experiment.manager.metrics] == [
            MuFidelity, AbPC, Sensitivity, Complexity,
        ]

    def test_gives_explainers_the_image_defaults(self, experiment):
        for name in SAMPLING_BASED:
            explainer = experiment.manager.get_explainer_by_id(explainer_id(experiment, name))
            assert isinstance(explainer.feature_mask_fn, Felzenszwalb)
            assert isinstance(explainer.baseline_fn, ZeroBaselineFunction)

        integrated_gradients = experiment.manager.get_explainer_by_id(
            explainer_id(experiment, "IntegratedGradients")
        )
        assert isinstance(integrated_gradients.baseline_fn, ZeroBaselineFunction)

    def test_gives_metrics_the_image_defaults(self, experiment):
        abpc = experiment.manager.get_metric_by_id(metric_id(experiment, AbPC))
        assert isinstance(abpc.baseline_fn, ZeroBaselineFunction)
        assert abpc.channel_dim == 1


# LRP says that it could not trace the model and goes on without the trace.
@pytest.mark.filterwarnings("ignore:Your model cannot be traced:UserWarning")
class TestModelThatCannotBeTraced:
    """The recommendation follows from the types of the layers. AE and RAP
    also need a model that ``torch.fx`` can trace. With a model that it cannot
    trace they are left out, and the experiment works with the rest.
    """

    @pytest.fixture
    def experiment(self, loader):
        torch.manual_seed(0)
        with pytest.warns(UserWarning, match="left out"):
            return build_experiment(CheckingCNN().eval(), loader)

    def test_the_explainers_that_cannot_be_set_up_are_named(self, loader):
        with pytest.warns(UserWarning, match="left out") as warned:
            build_experiment(CheckingCNN().eval(), loader)

        messages = [str(warning.message) for warning in warned]
        left_out = sorted(m.split()[0] for m in messages if "left out" in m)
        assert left_out == ["AE", "RAP"]
        assert all("cannot be traced" in m for m in messages if "left out" in m)

    def test_they_are_left_out_of_the_experiment_and_of_the_recommendation(self, experiment):
        names = [type(explainer).__name__ for explainer in experiment.manager.explainers]

        assert names == [name for name in RECOMMENDED_FOR_CNN if name not in ("AE", "RAP")]
        assert [explainer.__name__ for explainer in experiment.recommended.explainers] == names

    @pytest.mark.parametrize("name", ["Gradient", "IntegratedGradients", "LRPEpsilonPlus"])
    def test_the_other_explainers_explain_and_evaluate(self, experiment, name):
        pooled = postprocessor_id(experiment, SumAbs, Identity)
        metric = metric_id(experiment, Complexity)

        result = experiment.run_batch(explainer_id(experiment, name), pooled, metric, DATA_IDS)

        assert result["explanation"].shape[0] == len(DATA_IDS)
        assert result["explanation"].isfinite().all()
        assert result["evaluation"].isfinite().all()


class TestExplainAndEvaluate:
    @pytest.mark.parametrize("name", RECOMMENDED_FOR_CNN)
    def test_every_recommended_explainer_runs_with_every_metric(self, experiment, name):
        pooled = postprocessor_id(experiment, SumAbs, Identity)

        for metric in range(len(experiment.manager.metrics)):
            result = experiment.run_batch(explainer_id(experiment, name), pooled, metric, DATA_IDS)

            assert result["explanation"].shape[0] == len(DATA_IDS)
            assert result["explanation"].isfinite().all()
            assert result["postprocessed"].shape == (len(DATA_IDS), 16, 16)
            assert result["evaluation"].shape == (len(DATA_IDS),)
            if name not in SAMPLING_BASED:
                assert result["evaluation"].isfinite().all()

    def test_results_describe_the_requested_images(self, experiment, images, model):
        result = experiment.run_batch(
            explainer_id(experiment, "Gradient"), 0, metric_id(experiment, Complexity), [5, 2]
        )

        assert torch.equal(result["inputs"], images[[5, 2]])
        assert result["labels"].tolist() == [5 % 3, 2 % 3]
        assert torch.equal(result["targets"], model(images[[5, 2]]).argmax(-1))
        assert result["explanation"].shape == (2, 3, 16, 16)

    def test_every_default_post_processor_turns_a_gradient_into_a_map(self, experiment):
        gradient = explainer_id(experiment, "Gradient")
        complexity = metric_id(experiment, Complexity)

        for postprocessor in range(len(experiment.manager.postprocessors)):
            result = experiment.run_batch(gradient, postprocessor, complexity, [0, 1])

            assert result["postprocessed"].shape == (2, 16, 16)
            assert result["postprocessed"].isfinite().all()
            assert result["evaluation"].isfinite().all()

    def test_target_labels_explains_the_labels(self, model, loader):
        experiment = build_experiment(model, loader, target_labels=True)
        result = experiment.run_batch(explainer_id(experiment, "Gradient"), 0, 0, DATA_IDS)

        assert torch.equal(result["targets"], result["labels"])

    def test_channels_last_images_are_supported_through_channel_dim(self):
        class ChannelsLast(SmallCNN):
            def forward(self, x):
                return super().forward(x.permute(0, 3, 1, 2))

        torch.manual_seed(0)
        model = ChannelsLast().eval()
        loader = labelled_loader(quadrant_images(4).permute(0, 2, 3, 1), n_classes=3)
        experiment = build_experiment(model, loader, channel_dim=-1)

        result = experiment.run_batch(
            explainer_id(experiment, "Gradient"),
            postprocessor_id(experiment, SumAbs, Identity),
            metric_id(experiment, AbPC),
            [0, 1],
        )

        assert result["explanation"].shape == (2, 16, 16, 3)
        assert result["postprocessed"].shape == (2, 16, 16)
        assert result["evaluation"].isfinite().all()


class TestOptimize:
    @pytest.mark.parametrize(
        "name, tuned_parameters",
        [
            ("Gradient", set()),
            ("GradCam", {"explainer.interpolate_mode"}),
            ("SmoothGrad", {"explainer.noise_level", "explainer.n_iter"}),
            ("IntegratedGradients", {"explainer.n_steps", "explainer.baseline_fn.method"}),
            (
                "KernelShap",
                {
                    "explainer.n_samples",
                    "explainer.baseline_fn.method",
                    "explainer.feature_mask_fn.method",
                },
            ),
        ],
        ids=["Gradient", "GradCam", "SmoothGrad", "IntegratedGradients", "KernelShap"],
    )
    def test_tunes_the_explainer_and_the_post_processor(self, experiment, name, tuned_parameters):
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

        assert isinstance(optimized, OptimizationOutput)
        assert len(optimized.study.trials) == 3
        assert type(optimized.explainer).__name__ == name
        assert isinstance(optimized.postprocessor, PostProcessor)
        expected = tuned_parameters | {
            "postprocessor.pooling_fn.method",
            "postprocessor.normalization_fn.method",
        }
        assert expected <= set(optimized.study.best_params)

    def test_the_default_sampler_and_a_single_sample_work(self, experiment):
        experiment.predict_batch([0])

        optimized = experiment.optimize(
            data_ids=0,
            explainer_id=explainer_id(experiment, "SmoothGrad"),
            metric_id=metric_id(experiment, Complexity),
            direction="minimize",
            n_trials=3,
            seed=0,
        )

        assert len(optimized.study.trials) == 3
        assert optimized.study.best_value == min(
            trial.value for trial in optimized.study.trials if trial.value is not None
        )

    def test_the_registered_explainer_keeps_its_settings(self, experiment):
        smooth_grad = explainer_id(experiment, "SmoothGrad")
        registered = experiment.manager.get_explainer_by_id(smooth_grad)
        before = (registered.noise_level, registered.n_iter)
        experiment.predict_batch(DATA_IDS)

        optimized = experiment.optimize(
            DATA_IDS, smooth_grad, metric_id(experiment, AbPC), sampler="random", n_trials=3, seed=0
        )

        assert optimized.explainer is not registered
        assert (registered.noise_level, registered.n_iter) == before

    def test_the_optimized_explainer_explains_new_inputs(self, experiment, images, model):
        experiment.predict_batch(DATA_IDS)
        optimized = experiment.optimize(
            DATA_IDS,
            explainer_id(experiment, "IntegratedGradients"),
            metric_id(experiment, AbPC),
            sampler="random",
            n_trials=2,
            seed=0,
        )

        attributions = optimized.explainer.attribute(images[4:], model(images[4:]).argmax(-1))

        assert attributions.shape == (4, 3, 16, 16)
        assert optimized.postprocessor(attributions).shape == (4, 16, 16)

    def test_the_optimized_explainer_can_be_added_to_the_experiment(self, experiment):
        # As tutorials/auto_explanation_ts_example.py does.
        experiment.predict_batch(DATA_IDS)
        optimized = experiment.optimize(
            DATA_IDS,
            explainer_id(experiment, "SmoothGrad"),
            metric_id(experiment, AbPC),
            sampler="random",
            n_trials=2,
            seed=0,
        )

        added = experiment.manager.add_explainer(optimized.explainer)

        assert added == len(RECOMMENDED_FOR_CNN)
        assert experiment.explain_batch(DATA_IDS, added).shape == (4, 3, 16, 16)

    def test_optimize_works_as_the_first_call_like_in_the_readme(self, experiment):
        optimized = experiment.optimize(
            data_ids=range(4),
            explainer_id=2,
            metric_id=1,
            direction="maximize",
            sampler="tpe",
            n_trials=2,
            seed=42,
        )
        assert len(optimized.study.trials) == 2

    def test_the_optimized_explainer_can_be_evaluated_by_the_experiment(self, experiment):
        experiment.predict_batch(DATA_IDS)
        optimized = experiment.optimize(
            DATA_IDS,
            explainer_id(experiment, "SmoothGrad"),
            metric_id(experiment, AbPC),
            sampler="random",
            n_trials=2,
            seed=0,
        )
        assert optimized.explainer.model is experiment.model
        added = experiment.manager.add_explainer(optimized.explainer)

        result = experiment.run_batch(added, 0, metric_id(experiment, Complexity), DATA_IDS)

        assert result["evaluation"].shape == (4,)

    def test_the_optimized_components_are_those_of_the_best_trial(self, experiment):
        experiment.predict_batch(DATA_IDS)
        optimized = experiment.optimize(
            DATA_IDS,
            explainer_id(experiment, "SmoothGrad"),
            metric_id(experiment, AbPC),
            sampler="random",
            n_trials=4,
            seed=0,
        )
        best = optimized.study.best_trial

        assert optimized.explainer.noise_level == best.params["explainer.noise_level"]
        assert optimized.explainer.n_iter == best.params["explainer.n_iter"]
        assert type(optimized.postprocessor.pooling_fn).__name__.lower() == (
            best.params["postprocessor.pooling_fn.method"]
        )


class TestAttentionModel:
    """The same workflow on a model with an attention block."""

    @pytest.fixture
    def experiment(self, loader):
        torch.manual_seed(0)
        return build_experiment(TinyViT().eval(), loader)

    def test_recommends_attention_explainers_instead_of_cam(self, experiment):
        names = [type(explainer).__name__ for explainer in experiment.manager.explainers]

        assert experiment.recommended.detected_architectures == {Attention, Convolution, Linear}
        assert {"AttentionRollout", "TransformerAttribution"} <= set(names)
        assert not {"GradCam", "GuidedGradCam"} & set(names)

    @pytest.mark.parametrize("name", ["AttentionRollout", "TransformerAttribution", "Gradient"])
    def test_explains_and_evaluates(self, experiment, name):
        pooled = postprocessor_id(experiment, SumAbs, Identity)

        for metric_type in (AbPC, Complexity):
            result = experiment.run_batch(
                explainer_id(experiment, name), pooled, metric_id(experiment, metric_type), DATA_IDS
            )

            assert result["postprocessed"].shape == (4, 16, 16)
            assert result["evaluation"].shape == (4,) and result["evaluation"].isfinite().all()
