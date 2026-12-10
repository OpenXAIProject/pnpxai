"""Unit tests for the helpers in ``pnpxai.explainers.utils.utils``: the search
for a Grad-CAM target layer, the per-modality default functions and the small
formatting helpers.
"""

import pytest
import torch
from torch import nn

from pnpxai.explainers.utils import utils as helpers
from tests.toy_models import SmallCNN, linear_classifier, quadrant_images


class TestFindCamTargetLayer:
    def test_picks_the_layer_feeding_the_pool_after_the_last_convolution(self):
        model = SmallCNN()
        assert helpers.find_cam_target_layer(model) is model.relu2

    def test_picks_the_last_convolution_when_no_pool_follows(self):
        model = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(4 * 16 * 16, 3)
        )
        assert helpers.find_cam_target_layer(model) is model[0]

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="Known defect: the search checks for a missing convolution, but next() "
        "without a default raises StopIteration before that check is reached.",
    )
    def test_returns_none_without_a_convolution(self):
        try:
            layer = helpers.find_cam_target_layer(linear_classifier())
        except StopIteration:
            # Re-raised as an assertion: a StopIteration that leaves a test
            # breaks the generators pytest runs the test in.
            raise AssertionError("StopIteration instead of None") from None
        assert layer is None


class TestDefaultFeatureMasks:
    def test_image_masks_are_segment_ids_per_pixel(self):
        masks = helpers.get_default_feature_mask_fn("image")(quadrant_images(2))

        assert masks.shape == (2, 16, 16) and masks.dtype == torch.long
        for mask in masks:
            assert mask.unique().tolist() == list(range(mask.max().item() + 1))

    def test_text_has_no_default_mask(self):
        assert helpers.get_default_feature_mask_fn("text")(torch.ones(2, 5)) is None

    def test_image_and_text_masks_do_not_share_feature_ids(self):
        tokens = torch.zeros(2, 5, dtype=torch.long)

        image_mask, text_mask = helpers.get_default_feature_mask_fn(("image", "text"))(
            quadrant_images(2), tokens
        )

        first_text_id = image_mask.max().item() + 1
        assert text_mask.tolist() == [list(range(first_text_id, first_text_id + 5))] * 2

    def test_an_unknown_modality_is_rejected(self):
        with pytest.raises(NotImplementedError, match="audio"):
            helpers.get_default_feature_mask_fn("audio")


class TestDefaultBaselines:
    def test_images_are_replaced_by_zeros(self):
        images = quadrant_images(2)

        baseline = helpers.get_default_baseline_fn("image")(images)

        assert baseline.shape == images.shape and not baseline.any()

    def test_tokens_are_replaced_by_the_mask_token(self):
        tokens = torch.arange(10).view(2, 5)

        baseline = helpers.get_default_baseline_fn("text")(tokens, mask_token_id=7)

        assert baseline.shape == tokens.shape and baseline.dtype == torch.long
        assert (baseline == 7).all()

    def test_image_and_text_baselines_use_the_given_mask_token(self):
        images, tokens = quadrant_images(2), torch.arange(10).view(2, 5)

        image_baseline, text_baseline = helpers.get_default_baseline_fn(
            ("image", "text"), mask_token_id=7
        )(images, tokens)

        assert not image_baseline.any()
        assert (text_baseline == 7).all()

    def test_an_unknown_modality_is_rejected(self):
        with pytest.raises(NotImplementedError, match="audio"):
            helpers.get_default_baseline_fn("audio")


class TestSmallHelpers:
    @pytest.mark.parametrize(
        "obj, expected", [([1, 2], (1, 2)), ((1,), (1,)), (3, (3,)), (None, (None,))]
    )
    def test_format_to_tuple(self, obj, expected):
        assert helpers._format_to_tuple(obj) == expected

    def test_a_tensor_is_one_item_not_a_sequence(self):
        tensor = torch.zeros(3)
        (item,) = helpers._format_to_tuple(tensor)
        assert item is tensor

    def test_the_captum_wrapper_keeps_the_model_and_its_outputs(self):
        model, images = SmallCNN().eval(), quadrant_images(2)

        wrapped = helpers.captum_wrap_model_input(model)

        assert wrapped.module is model
        assert torch.equal(wrapped(images), model(images))

    def test_the_captum_wrapper_unwraps_data_parallel(self):
        model = SmallCNN()
        assert helpers.captum_wrap_model_input(nn.DataParallel(model)).module is model
