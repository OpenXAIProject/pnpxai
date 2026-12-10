"""Unit tests for the feature mask functions."""

import pytest
import torch

from pnpxai.explainers.utils.feature_masks import (
    FEATURE_MASK_FUNCTIONS_FOR_IMAGE,
    FEATURE_MASK_FUNCTIONS_FOR_TEXT,
    FEATURE_MASK_FUNCTIONS_FOR_TIME_SERIES,
    FeatureMaskFunction,
    Felzenszwalb,
    NoMask1d,
    NoMask2d,
    NoMaskAdaptive,
    Quickshift,
    Slic,
)
from tests.toy_models import quadrant_images

SEGMENTERS = {
    "felzenszwalb": Felzenszwalb,
    "quickshift": Quickshift,
    "slic": Slic,
}


@pytest.fixture
def images():
    return quadrant_images(2)


class TestImageSegmenters:
    @pytest.mark.parametrize("name", sorted(SEGMENTERS))
    def test_returns_one_integer_label_per_pixel(self, name, images):
        mask = SEGMENTERS[name]()(images)

        assert mask.shape == (2, 16, 16)
        assert mask.dtype == torch.long
        assert mask.device == images.device

    @pytest.mark.parametrize("name", sorted(SEGMENTERS))
    def test_is_deterministic(self, name, images):
        segmenter = SEGMENTERS[name]()
        assert torch.equal(segmenter(images), segmenter(images))

    @pytest.mark.parametrize("name", sorted(SEGMENTERS))
    def test_does_not_change_the_input(self, name, images):
        before = images.clone()
        SEGMENTERS[name]()(images)
        assert torch.equal(images, before)

    def test_felzenszwalb_separates_distinct_regions(self, images):
        for mask in Felzenszwalb()(images):
            assert mask.unique().numel() >= 2

    def test_felzenszwalb_keeps_a_flat_image_in_one_segment(self):
        mask = Felzenszwalb()(torch.full((1, 3, 16, 16), 0.5))
        assert mask.unique().tolist() == [0]

    def test_quickshift_accepts_single_channel_images(self, images):
        assert Quickshift()(images[:, :1]).shape == (2, 16, 16)

    def test_tunables_name_the_stored_parameters(self):
        for segmenter in (Felzenszwalb(), Quickshift(), Slic()):
            for name in segmenter.get_tunables():
                assert hasattr(segmenter, name)

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="Known defect: Felzenszwalb ignores min_size and always passes 50.",
    )
    def test_felzenszwalb_uses_min_size(self, images):
        # With 256 pixels, a minimum size of 250 leaves room for one segment.
        mask = Felzenszwalb(min_size=250)(images[:1])
        assert mask.unique().numel() == 1


class TestSequenceMasks:
    def test_no_mask_1d_gives_every_token_its_own_feature(self):
        mask = NoMask1d()(torch.zeros(3, 5, dtype=torch.long))
        assert torch.equal(mask, torch.arange(5).expand(3, 5))

    def test_no_mask_2d_gives_every_time_step_its_own_feature(self):
        mask = NoMask2d()(torch.zeros(3, 1, 5))
        assert torch.equal(mask, torch.arange(5).expand(3, 1, 5))

    def test_adaptive_mask_follows_the_number_of_dimensions(self):
        adaptive = NoMaskAdaptive()
        assert adaptive(torch.zeros(2, 5)).shape == (2, 5)
        assert adaptive(torch.zeros(2, 1, 5)).shape == (2, 1, 5)

    def test_adaptive_mask_rejects_other_shapes(self):
        with pytest.raises(Exception, match="Unsupported number of dimensions"):
            NoMaskAdaptive()(torch.zeros(2, 3, 4, 4))

    @pytest.mark.xfail(
        strict=True,
        raises=RuntimeError,
        reason="Known defect: NoMask2d builds its mask for one channel and fails on more.",
    )
    def test_no_mask_2d_supports_several_channels(self):
        mask = NoMask2d()(torch.zeros(3, 2, 5))
        assert mask.shape == (3, 2, 5)


class TestFromMethod:
    @pytest.mark.parametrize(
        "method, expected_type",
        [
            ("felzenszwalb", Felzenszwalb),
            ("quickshift", Quickshift),
            ("slic", Slic),
            ("no_mask_1d", NoMask1d),
            ("no_mask_2d", NoMaskAdaptive),
        ],
    )
    def test_builds_the_named_function(self, method, expected_type):
        assert type(FeatureMaskFunction.from_method(method)) is expected_type

    def test_passes_keyword_arguments(self):
        assert FeatureMaskFunction.from_method("felzenszwalb", scale=10.0).scale == 10.0

    def test_rejects_an_unknown_method(self):
        with pytest.raises(ValueError):
            FeatureMaskFunction.from_method("no_such_mask")

    def test_each_modality_offers_its_masks(self):
        assert set(FEATURE_MASK_FUNCTIONS_FOR_IMAGE) == {"felzenszwalb", "quickshift", "slic"}
        assert set(FEATURE_MASK_FUNCTIONS_FOR_TEXT) == {"no_mask_1d"}
        assert set(FEATURE_MASK_FUNCTIONS_FOR_TIME_SERIES) == {"no_mask_2d"}
