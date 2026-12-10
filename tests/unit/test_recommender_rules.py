"""Unit tests for the recommendation rules, without running any explainer.

The rule under test: recommend the explainers that the modality offers and
that support at least one detected module type, and drop the CAM explainers
when the model has module types other than convolution and linear layers.
"""

import pytest
from torch import nn

from pnpxai.core.detector.types import Attention, Convolution, Embedding, Linear, LSTM, RNN
from pnpxai.core.modality import ImageModality, TextModality, TimeSeriesModality
from pnpxai.core.recommender.recommender import (
    CAM_BASED_EXPLAINERS,
    RecommendationMap,
    RecommenderOutput,
    XaiRecommender,
)
from pnpxai.explainers import (
    AVAILABLE_EXPLAINERS,
    AttentionRollout,
    Gradient,
    GradCam,
    GuidedGradCam,
    KernelShap,
    LRPEpsilonPlus,
    Lime,
    TransformerAttribution,
)
from tests.toy_models import SmallCNN

ARCHITECTURES = {
    "conv+linear": {Convolution, Linear},
    "conv": {Convolution},
    "linear": {Linear},
    "attention+conv+linear": {Attention, Convolution, Linear},
    "lstm+linear": {LSTM, Linear},
    "rnn": {RNN},
    "embedding+linear": {Embedding, Linear},
}
MODALITIES = {
    "image": ImageModality,
    "text": TextModality,
    "time_series": TimeSeriesModality,
}


def expected_recommendation(modality, architecture):
    recommended = {
        explainer
        for explainer in modality.EXPLAINERS
        if set(explainer.SUPPORTED_MODULES) & architecture
    }
    if architecture - {Convolution, Linear}:
        recommended -= CAM_BASED_EXPLAINERS
    return recommended


@pytest.fixture
def recommender():
    return XaiRecommender()


class TestArchitectureMap:
    def test_lists_every_explainer_under_each_supported_module(self, recommender):
        data = recommender.architecture_to_explainers_map.data
        for explainer in AVAILABLE_EXPLAINERS:
            for module_type in explainer.SUPPORTED_MODULES:
                assert explainer in data[module_type]

    def test_lists_nothing_else(self, recommender):
        for module_type, explainers in recommender.architecture_to_explainers_map.data.items():
            assert all(module_type in explainer.SUPPORTED_MODULES for explainer in explainers)

    def test_print_tabular_shows_one_row_per_module_type(self, recommender, capsys):
        recommender.architecture_to_explainers_map.print_tabular()
        printed = capsys.readouterr().out

        assert "architecture" in printed and "explainers" in printed
        for module_type in recommender.architecture_to_explainers_map.data:
            assert module_type.__name__ in printed


class TestFilterExplainers:
    @pytest.mark.parametrize("modality_name", sorted(MODALITIES))
    @pytest.mark.parametrize("architecture_name", sorted(ARCHITECTURES))
    def test_follows_the_rule(self, recommender, modality_name, architecture_name):
        modality, architecture = MODALITIES[modality_name](), ARCHITECTURES[architecture_name]

        recommended = recommender._filter_explainers(modality, architecture)

        assert len(recommended) == len(set(recommended))
        assert set(recommended) == expected_recommendation(modality, architecture)

    def test_cam_explainers_need_a_purely_convolutional_model(self, recommender):
        plain = recommender._filter_explainers(ImageModality(), {Convolution, Linear})
        with_attention = recommender._filter_explainers(
            ImageModality(), {Attention, Convolution, Linear}
        )

        assert {GradCam, GuidedGradCam} <= set(plain)
        assert not {GradCam, GuidedGradCam} & set(with_attention)

    def test_attention_explainers_need_attention(self, recommender):
        plain = recommender._filter_explainers(ImageModality(), {Convolution, Linear})
        with_attention = recommender._filter_explainers(
            ImageModality(), {Attention, Convolution, Linear}
        )

        assert not {AttentionRollout, TransformerAttribution} & set(plain)
        assert {AttentionRollout, TransformerAttribution} <= set(with_attention)

    def test_text_never_gets_image_only_explainers(self, recommender):
        recommended = set(recommender._filter_explainers(TextModality(), {Convolution, Linear}))

        assert recommended <= set(TextModality.EXPLAINERS)
        assert not {GradCam, GuidedGradCam, AttentionRollout} & recommended
        assert {Gradient, KernelShap, Lime} <= recommended

    def test_convolution_only_rules_are_not_offered_for_recurrent_models(self, recommender):
        recommended = recommender._filter_explainers(TextModality(), {LSTM, Linear})
        assert LRPEpsilonPlus not in recommended and Gradient in recommended

    def test_several_modalities_keep_what_all_of_them_offer(self, recommender):
        architecture = {Convolution, Linear}
        both = recommender._filter_explainers((ImageModality(), TextModality()), architecture)

        assert set(both) == expected_recommendation(
            ImageModality(), architecture
        ) & expected_recommendation(TextModality(), architecture)

    def test_an_unsupported_architecture_gets_no_recommendation(self, recommender):
        assert recommender._filter_explainers(ImageModality(), {Embedding}) == []


class TestRecommend:
    def test_reports_the_architecture_and_sorts_explainers_by_name(self, recommender):
        output = recommender.recommend(ImageModality(), SmallCNN())

        assert isinstance(output, RecommenderOutput)
        assert output.detected_architectures == {Convolution, Linear}
        names = [explainer.__name__ for explainer in output.explainers]
        assert names == sorted(names)
        assert set(output.explainers) == expected_recommendation(
            ImageModality(), {Convolution, Linear}
        )

    def test_print_tabular_names_architectures_and_explainers(self, recommender, capsys):
        recommender.recommend(ImageModality(), SmallCNN()).print_tabular()
        printed = capsys.readouterr().out

        assert "detected_architectures" in printed and "Convolution" in printed
        assert "explainers" in printed and "GradCam" in printed

    @pytest.mark.xfail(
        strict=True,
        raises=TypeError,
        reason="Known defect: recommend() fails on a model with no detectable module type.",
    )
    def test_a_model_without_known_modules_gets_an_empty_recommendation(self, recommender):
        output = recommender.recommend(ImageModality(), nn.Sequential(nn.Flatten(), nn.ReLU()))
        assert output.explainers == []


class TestRecommendationMap:
    def test_prints_string_and_class_keys(self, capsys):
        recommendation_map = RecommendationMap(
            {"text": {Gradient}, Linear: {Lime, KernelShap}}, ["key", "values"]
        )
        recommendation_map.print_tabular()
        printed = capsys.readouterr().out

        assert "text" in printed and "Linear" in printed
        assert "KernelShap, Lime" in printed
