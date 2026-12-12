"""Unit tests for the modality definitions and their defaults."""

import pytest

from pnpxai.core.modality import ImageModality, Modality, TextModality, TimeSeriesModality
from pnpxai.explainers import (
    AE,
    AVAILABLE_EXPLAINERS,
    AttentionRollout,
    GradCam,
    GuidedGradCam,
    RAP,
    TransformerAttribution,
    UCAG,
)
from pnpxai.explainers.utils.baselines import (
    BaselineFunction,
    MeanBaselineFunction,
    TokenBaselineFunction,
    ZeroBaselineFunction,
)
from pnpxai.explainers.utils.feature_masks import (
    FeatureMaskFunction,
    Felzenszwalb,
    NoMask1d,
    NoMaskAdaptive,
)
from pnpxai.explainers.utils.function_selectors import FunctionSelector
from pnpxai.explainers.utils.postprocess import (
    Identity,
    NormalizationFunction,
    PoolingFunction,
    PostProcessor,
    SumPos,
)


def test_modality_is_abstract():
    with pytest.raises(TypeError):
        Modality(channel_dim=1)


class TestImageModality:
    def test_defaults(self):
        modality = ImageModality()

        assert modality.channel_dim == 1
        assert isinstance(modality.get_default_baseline_fn(), ZeroBaselineFunction)
        mask_fn = modality.get_default_feature_mask_fn()
        assert isinstance(mask_fn, Felzenszwalb) and mask_fn.scale == 250

    def test_selectors_offer_the_image_functions(self):
        modality = ImageModality()

        assert set(modality.baseline_fn_selector.choices) == {
            "zeros", "mean", "invert", "gaussian_blur",
        }
        assert set(modality.feature_mask_fn_selector.choices) == {
            "felzenszwalb", "quickshift", "slic",
        }
        assert len(modality.pooling_fn_selector.choices) == 10
        assert modality.normalization_fn_selector.choices == ["minmax", "identity"]

    def test_default_postprocessors_combine_every_pooling_and_normalization(self):
        modality = ImageModality()
        postprocessors = modality.get_default_postprocessors()

        assert all(isinstance(postprocessor, PostProcessor) for postprocessor in postprocessors)
        combinations = {
            (type(postprocessor.pooling_fn), type(postprocessor.normalization_fn))
            for postprocessor in postprocessors
        }
        assert len(postprocessors) == len(combinations) == 20

    def test_channel_dim_reaches_the_selected_functions(self):
        modality = ImageModality(channel_dim=-1)

        assert modality.pooling_fn_selector.select("sumpos").channel_dim == -1
        assert modality.baseline_fn_selector.select("mean").dim == -1
        assert all(
            postprocessor.pooling_fn.channel_dim == -1
            for postprocessor in modality.get_default_postprocessors()
        )


class TestTextModality:
    def test_defaults(self):
        modality = TextModality(mask_token_id=7)

        assert (modality.channel_dim, modality.mask_token_id) == (-1, 7)
        baseline_fn = modality.get_default_baseline_fn()
        assert isinstance(baseline_fn, TokenBaselineFunction) and baseline_fn.token_id == 7
        assert isinstance(modality.get_default_feature_mask_fn(), NoMask1d)

    def test_selectors_offer_the_text_functions(self):
        modality = TextModality()

        assert modality.baseline_fn_selector.choices == ["token"]
        assert modality.feature_mask_fn_selector.choices == ["no_mask_1d"]
        assert len(modality.get_default_postprocessors()) == 20


class TestTimeSeriesModality:
    def test_defaults(self):
        modality = TimeSeriesModality()

        assert modality.channel_dim == -1
        assert isinstance(modality.get_default_baseline_fn(), ZeroBaselineFunction)
        assert isinstance(modality.get_default_feature_mask_fn(), NoMaskAdaptive)

    def test_selectors_offer_the_time_series_functions(self):
        modality = TimeSeriesModality()

        assert modality.baseline_fn_selector.choices == ["zeros", "mean"]
        assert modality.feature_mask_fn_selector.choices == ["no_mask_2d"]
        assert isinstance(modality.baseline_fn_selector.select("mean"), MeanBaselineFunction)

    def test_attributions_are_left_unpooled(self):
        (postprocessor,) = TimeSeriesModality().get_default_postprocessors()

        assert isinstance(postprocessor.pooling_fn, Identity)
        assert isinstance(postprocessor.normalization_fn, Identity)


class TestExplainerRegistries:
    def test_image_offers_every_available_explainer(self):
        assert ImageModality.EXPLAINERS == AVAILABLE_EXPLAINERS

    def test_time_series_leaves_out_the_explainers_for_images_only(self):
        # UCAG crops and enlarges images, AE propagates through 2D convolutions.
        offered = TimeSeriesModality.EXPLAINERS

        assert set(AVAILABLE_EXPLAINERS) - set(offered) == {UCAG, AE}
        assert offered == tuple(
            explainer for explainer in AVAILABLE_EXPLAINERS if explainer in offered
        )

    def test_text_offers_its_own_shorter_list(self):
        text_explainers = set(TextModality.EXPLAINERS)

        assert len(TextModality.EXPLAINERS) == 11
        assert text_explainers < set(AVAILABLE_EXPLAINERS)
        assert not text_explainers & {
            GradCam, GuidedGradCam, UCAG, RAP, AE, AttentionRollout, TransformerAttribution,
        }


class TestSelectors:
    @pytest.mark.parametrize("modality_type", [ImageModality, TextModality, TimeSeriesModality])
    def test_map_fn_selector_finds_the_selector_for_each_function_type(self, modality_type):
        modality = modality_type()

        assert modality.map_fn_selector(BaselineFunction) is modality.baseline_fn_selector
        assert modality.map_fn_selector(FeatureMaskFunction) is modality.feature_mask_fn_selector
        assert modality.map_fn_selector(PoolingFunction) is modality.pooling_fn_selector
        assert modality.map_fn_selector(NormalizationFunction) is modality.normalization_fn_selector
        assert modality.map_fn_selector(int) is None

    def test_custom_selectors_replace_the_defaults(self):
        pooling = FunctionSelector({"sumpos": SumPos}, default_kwargs={"channel_dim": 1})
        modality = ImageModality(pooling_fn_selector=pooling)

        assert modality.pooling_fn_selector is pooling
        # One pooling choice times the two default normalizations.
        assert len(modality.get_default_postprocessors()) == 2

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="Known defect: modalities share the module-level registries, "
        "so adding a function to one selector adds it to every modality.",
    )
    def test_customising_one_modality_leaves_the_others_alone(self):
        modality = ImageModality()
        try:
            modality.pooling_fn_selector.add("custom", SumPos)
            assert "custom" not in ImageModality().pooling_fn_selector.choices
        finally:
            modality.pooling_fn_selector.delete("custom")
