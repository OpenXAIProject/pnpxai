"""Unit tests for the explainer and metric registries the framework reads."""

import pytest

from pnpxai.core.detector import types
from pnpxai.evaluator.metrics import (
    AVAILABLE_METRICS,
    PIXEL_FLIPPING_METRICS,
    AbPC,
    Complexity,
    LeRF,
    Metric,
    MoRF,
    MuFidelity,
    Sensitivity,
)
from pnpxai.explainers import (
    ATTENTION_SPECIFIC_EXPLAINERS,
    AVAILABLE_EXPLAINERS,
    CAM_BASED_EXPLAINERS,
    GRADIENT_BASED_EXPLAINERS,
    PERTURBATION_BASED_EXPLAINERS,
    Explainer,
)

MODULE_TYPES = {
    types.Linear,
    types.Convolution,
    types.LSTM,
    types.RNN,
    types.Attention,
    types.Embedding,
}


class TestExplainerRegistry:
    def test_lists_every_explainer_once(self):
        assert len(set(AVAILABLE_EXPLAINERS)) == len(AVAILABLE_EXPLAINERS)
        names = [explainer.__name__ for explainer in AVAILABLE_EXPLAINERS]
        assert len(set(names)) == len(names)

    @pytest.mark.parametrize(
        "explainer_type", AVAILABLE_EXPLAINERS, ids=lambda explainer: explainer.__name__
    )
    def test_every_entry_follows_the_explainer_interface(self, explainer_type):
        assert issubclass(explainer_type, Explainer)
        assert explainer_type.EXPLANATION_TYPE == "attribution"
        assert callable(explainer_type.attribute) and callable(explainer_type.get_tunables)
        # The recommender matches these against the detected module types.
        assert set(explainer_type.SUPPORTED_MODULES) <= MODULE_TYPES

    @pytest.mark.parametrize(
        "category",
        [
            CAM_BASED_EXPLAINERS,
            GRADIENT_BASED_EXPLAINERS,
            PERTURBATION_BASED_EXPLAINERS,
            ATTENTION_SPECIFIC_EXPLAINERS,
        ],
        ids=["cam", "gradient", "perturbation", "attention"],
    )
    def test_every_categorised_explainer_is_available(self, category):
        assert set(category) <= set(AVAILABLE_EXPLAINERS)

    def test_categories_do_not_overlap(self):
        categories = [
            CAM_BASED_EXPLAINERS,
            GRADIENT_BASED_EXPLAINERS,
            PERTURBATION_BASED_EXPLAINERS,
            ATTENTION_SPECIFIC_EXPLAINERS,
        ]
        members = [explainer for category in categories for explainer in category]
        assert len(set(members)) == len(members)


class TestMetricRegistry:
    def test_pixel_flipping_metrics(self):
        assert PIXEL_FLIPPING_METRICS == [MoRF, LeRF, AbPC]
        assert AVAILABLE_METRICS == PIXEL_FLIPPING_METRICS

    @pytest.mark.parametrize(
        "metric_type",
        [MuFidelity, Sensitivity, Complexity, MoRF, LeRF, AbPC],
        ids=lambda metric: metric.__name__,
    )
    def test_every_metric_follows_the_metric_interface(self, metric_type):
        assert issubclass(metric_type, Metric)
        assert metric_type.SUPPORTED_EXPLANATION_TYPE == "attribution"
        assert callable(metric_type.evaluate)
