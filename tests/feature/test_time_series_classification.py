"""Feature tests: explaining a time-series classifier with
``AutoExplanationForTSClassification``, as in
``tutorials/auto_explanation_ts_example.py``.

Series are ``(batch, channels, length)``, as produced by ``tsai``.
"""

import pytest
import torch

from pnpxai import AutoExplanationForTSClassification
from pnpxai.evaluator.metrics import AbPC, Complexity, MuFidelity, Sensitivity
from pnpxai.explainers.utils.baselines import ZeroBaselineFunction
from pnpxai.explainers.utils.feature_masks import NoMaskAdaptive
from pnpxai.explainers.utils.postprocess import Identity
from tests.toy_models import SERIES_LENGTH, TinyTimeSeriesNet, labelled_loader, random_series

RECOMMENDED = [
    "GradCam", "Gradient", "GradientXInput", "GuidedGradCam", "IntegratedGradients",
    "KernelShap", "LRPEpsilonAlpha2Beta1", "LRPEpsilonGammaBox", "LRPEpsilonPlus",
    "LRPUniformEpsilon", "Lime", "RAP", "SmoothGrad", "VarGrad",
]
SAMPLING_BASED = ("KernelShap", "Lime")
DATA_IDS = [0, 1, 2]


def build_experiment(n_channels=1):
    torch.manual_seed(0)
    model = TinyTimeSeriesNet(n_channels).eval()
    loader = labelled_loader(random_series(6, n_channels), n_classes=2, batch_size=3)
    return AutoExplanationForTSClassification(
        model,
        loader,
        input_extractor=lambda batch: batch[0],
        label_extractor=lambda batch: batch[-1],
        target_extractor=lambda outputs: outputs.argmax(-1),
    )


def explainer_id(experiment, name):
    return [type(explainer).__name__ for explainer in experiment.manager.explainers].index(name)


def metric_id(experiment, metric_type):
    return [type(metric) for metric in experiment.manager.metrics].index(metric_type)


def explainer_cases(known_defects):
    """One case per recommended explainer, with the known failures marked."""
    return [
        pytest.param(
            name,
            marks=pytest.mark.xfail(strict=True, **known_defects[name])
            if name in known_defects
            else (),
        )
        for name in RECOMMENDED
    ]


@pytest.fixture
def experiment():
    return build_experiment()


class TestSetup:
    def test_recommends_explainers_for_a_convolutional_model(self, experiment):
        assert [type(explainer).__name__ for explainer in experiment.manager.explainers] == (
            RECOMMENDED
        )

    def test_keeps_attributions_unpooled(self, experiment):
        (postprocessor,) = experiment.manager.postprocessors
        assert isinstance(postprocessor.pooling_fn, Identity)
        assert isinstance(postprocessor.normalization_fn, Identity)

    def test_offers_the_four_default_metrics(self, experiment):
        assert [type(metric) for metric in experiment.manager.metrics] == [
            MuFidelity, AbPC, Sensitivity, Complexity,
        ]

    def test_gives_explainers_and_metrics_the_time_series_defaults(self, experiment):
        for name in SAMPLING_BASED:
            explainer = experiment.manager.get_explainer_by_id(explainer_id(experiment, name))
            assert isinstance(explainer.feature_mask_fn, NoMaskAdaptive)
            assert isinstance(explainer.baseline_fn, ZeroBaselineFunction)

        mu_fidelity = experiment.manager.get_metric_by_id(metric_id(experiment, MuFidelity))
        abpc = experiment.manager.get_metric_by_id(metric_id(experiment, AbPC))
        assert mu_fidelity.mask_agg_dim == -2
        assert abpc.channel_dim == -1 and isinstance(abpc.baseline_fn, ZeroBaselineFunction)


class TestExplainAndEvaluate:
    @pytest.mark.parametrize(
        "name",
        explainer_cases(
            {
                "GradCam": dict(
                    raises=NotImplementedError,
                    reason="Known defect: Grad-CAM is recommended for time series, but its "
                    "default bilinear interpolation only accepts images.",
                )
            }
        ),
    )
    def test_every_recommended_explainer_runs_with_every_metric(self, experiment, name):
        for metric in range(len(experiment.manager.metrics)):
            result = experiment.run_batch(explainer_id(experiment, name), 0, metric, DATA_IDS)

            assert result["explanation"].shape == (3, 1, SERIES_LENGTH)
            assert result["explanation"].isfinite().all()
            assert result["evaluation"].shape == (3,)
            if name not in SAMPLING_BASED:
                assert result["evaluation"].isfinite().all()

    def test_the_post_processed_map_is_the_explanation(self, experiment):
        result = experiment.run_batch(explainer_id(experiment, "Gradient"), 0, 0, DATA_IDS)
        assert torch.equal(result["postprocessed"], result["explanation"])

    def test_grad_cam_works_with_linear_interpolation(self, experiment):
        grad_cam = experiment.manager.get_explainer_by_id(explainer_id(experiment, "GradCam"))
        added = experiment.manager.add_explainer(grad_cam.set_kwargs(interpolate_mode="linear"))

        result = experiment.run_batch(added, 0, metric_id(experiment, Complexity), DATA_IDS)

        assert result["explanation"].shape == (3, 1, SERIES_LENGTH)


class TestOptimize:
    @pytest.mark.parametrize("name", ["Gradient", "IntegratedGradients", "KernelShap"])
    def test_tunes_an_explainer_against_abpc(self, experiment, name):
        # The tutorial tunes KernelShap against AbPC.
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
        assert type(optimized.explainer).__name__ == name
        inputs = experiment.manager.batch_data_by_ids(DATA_IDS)[0]
        targets = experiment.manager.batch_outputs_by_ids(DATA_IDS).argmax(-1)
        assert optimized.explainer.attribute(inputs, targets).shape == inputs.shape


class TestMultivariateSeries:
    @pytest.fixture
    def experiment(self):
        return build_experiment(n_channels=2)

    @pytest.mark.parametrize(
        "name", ["Gradient", "IntegratedGradients", "LRPUniformEpsilon", "RAP"]
    )
    def test_gradient_and_relevance_explainers_handle_several_channels(self, experiment, name):
        result = experiment.run_batch(
            explainer_id(experiment, name), 0, metric_id(experiment, AbPC), DATA_IDS
        )

        assert result["explanation"].shape == (3, 2, SERIES_LENGTH)
        assert result["evaluation"].isfinite().all()

    @pytest.mark.parametrize("name", SAMPLING_BASED)
    @pytest.mark.xfail(
        strict=True,
        raises=RuntimeError,
        reason="Known defect: the default time-series feature mask is built for one "
        "channel, so LIME and KernelSHAP fail on multivariate series.",
    )
    def test_sampling_explainers_handle_several_channels(self, experiment, name):
        result = experiment.run_batch(
            explainer_id(experiment, name), 0, metric_id(experiment, AbPC), DATA_IDS
        )
        assert result["explanation"].shape == (3, 2, SERIES_LENGTH)
