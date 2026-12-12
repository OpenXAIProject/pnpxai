"""Integration tests: detector, modality and recommender working on whole models.

The expected lists are spelled out on purpose. A change to an explainer's
supported modules or to a modality's registry changes what users are offered,
and should show up here as a failing test.
"""

import pytest
import torch
from torch import nn

from pnpxai import XaiRecommender, detect_model_architecture
from pnpxai.core.detector.types import Attention, Convolution, Embedding, Linear, LSTM
from pnpxai.core.modality import ImageModality, TextModality, TimeSeriesModality
from pnpxai.explainers import Explainer, RAP, UCAG
from tests.toy_models import (
    SmallCNN,
    TinyTextNet,
    TinyTimeSeriesNet,
    TinyViT,
    quadrant_images,
)


class LSTMTextNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(20, 8)
        self.lstm = nn.LSTM(8, 8, batch_first=True)
        self.fc = nn.Linear(8, 2)

    def forward(self, input_ids):
        hidden, _ = self.lstm(self.embedding(input_ids))
        return self.fc(hidden[:, -1])


FOR_CNN = [
    "GradCam", "Gradient", "GradientXInput", "GuidedGradCam", "IntegratedGradients",
    "KernelShap", "LRPEpsilonAlpha2Beta1", "LRPEpsilonGammaBox", "LRPEpsilonPlus",
    "LRPUniformEpsilon", "Lime", "RAP", "SmoothGrad", "VarGrad",
]
# AE and UCAG are offered for images only.
FOR_CNN_ON_IMAGES = [
    "AE", "GradCam", "Gradient", "GradientXInput", "GuidedGradCam", "IntegratedGradients",
    "KernelShap", "LRPEpsilonAlpha2Beta1", "LRPEpsilonGammaBox", "LRPEpsilonPlus",
    "LRPUniformEpsilon", "Lime", "RAP", "SmoothGrad", "UCAG", "VarGrad",
]
# AE is offered because of the convolution that embeds the patches.
FOR_VIT = [
    "AE", "AttentionRollout", "Gradient", "GradientXInput", "IntegratedGradients",
    "KernelShap", "LRPEpsilonAlpha2Beta1", "LRPEpsilonGammaBox", "LRPEpsilonPlus",
    "LRPUniformEpsilon", "Lime", "RAP", "SmoothGrad", "TransformerAttribution", "VarGrad",
]
FOR_TEXT = [
    "Gradient", "GradientXInput", "IntegratedGradients", "KernelShap", "LRPUniformEpsilon",
    "Lime", "SmoothGrad", "VarGrad",
]

# name: (model class, modality class, detected module types, recommended explainers)
CASES = {
    "cnn-image": (SmallCNN, ImageModality, {Convolution, Linear}, FOR_CNN_ON_IMAGES),
    "cnn-time-series": (TinyTimeSeriesNet, TimeSeriesModality, {Convolution, Linear}, FOR_CNN),
    "vit-image": (TinyViT, ImageModality, {Attention, Convolution, Linear}, FOR_VIT),
    "mlp-text": (TinyTextNet, TextModality, {Embedding, Linear}, FOR_TEXT),
    "lstm-text": (LSTMTextNet, TextModality, {Embedding, LSTM, Linear}, FOR_TEXT),
}


@pytest.mark.parametrize("case", sorted(CASES))
class TestRecommendationPerModel:
    def test_detects_the_architecture(self, case):
        model_type, _, expected_architecture, _ = CASES[case]
        assert detect_model_architecture(model_type()) == expected_architecture

    def test_recommends_the_expected_explainers(self, case):
        model_type, modality_type, expected_architecture, expected_names = CASES[case]

        output = XaiRecommender().recommend(modality_type(), model_type())

        assert output.detected_architectures == expected_architecture
        assert [explainer.__name__ for explainer in output.explainers] == expected_names

    def test_every_recommendation_can_be_built_from_the_model_alone(self, case):
        # AutoExplanation builds each recommended explainer exactly like this.
        model_type, modality_type, _, _ = CASES[case]
        model = model_type()

        for explainer_type in XaiRecommender().recommend(modality_type(), model).explainers:
            explainer = explainer_type(model=model)
            assert isinstance(explainer, Explainer) and explainer.model is model


def recommended_for(model):
    return XaiRecommender().recommend(ImageModality(), model).explainers


def explain(explainer_type, model):
    images = quadrant_images(2)
    return explainer_type(model=model).attribute(images, model(images).argmax(-1))


@pytest.mark.parametrize(
    "explainer_type",
    [
        pytest.param(
            explainer,
            id=explainer.__name__,
            marks=pytest.mark.xfail(
                strict=True,
                raises=RuntimeError,
                reason="Known defect: UCAG is recommended for every CNN, but it enlarges its "
                "crops, and a model with a linear layer of fixed width rejects their size.",
            )
            if explainer is UCAG
            else (),
        )
        for explainer in recommended_for(SmallCNN())
    ],
)
def test_every_explainer_recommended_for_a_cnn_explains_it(explainer_type):
    torch.manual_seed(0)
    attributions = explain(explainer_type, SmallCNN().eval())

    assert attributions.shape[0] == 2 and attributions.isfinite().all()


@pytest.mark.parametrize(
    "explainer_type",
    [
        pytest.param(
            explainer,
            id=explainer.__name__,
            marks=pytest.mark.xfail(
                strict=True,
                raises=KeyError,
                reason="Known defect: RAP is recommended for every model with linear or "
                "convolution layers, but has no rule for some operations (here Tensor.mean).",
            )
            if explainer is RAP
            else (),
        )
        for explainer in recommended_for(TinyViT())
    ],
)
def test_every_explainer_recommended_for_an_attention_model_explains_it(explainer_type):
    torch.manual_seed(0)
    attributions = explain(explainer_type, TinyViT().eval())

    assert attributions.shape[0] == 2 and attributions.isfinite().all()
