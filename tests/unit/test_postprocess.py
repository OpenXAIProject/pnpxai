"""Unit tests for pooling, normalization and ``PostProcessor``."""

import pytest
import torch

from pnpxai.explainers.utils import postprocess
from pnpxai.explainers.utils.postprocess import (
    NORMALIZATION_FUNCTIONS_FOR_IMAGE,
    NORMALIZATION_FUNCTIONS_FOR_TEXT,
    NORMALIZATION_FUNCTIONS_FOR_TIME_SERIES,
    POOLING_FUNCTIONS,
    POOLING_FUNCTIONS_FOR_IMAGE,
    POOLING_FUNCTIONS_FOR_TEXT,
    POOLING_FUNCTIONS_FOR_TIME_SERIES,
    Identity,
    MinMax,
    PostProcessor,
    SumPos,
    minmax,
)

# One sample, two channels, 2x2 pixels, with signs chosen so that every
# pooling function gives a different map.
ATTRS = torch.tensor(
    [
        [
            [[1.0, -2.0], [3.0, -4.0]],
            [[-3.0, 2.0], [1.0, -1.0]],
        ]
    ]
)

# Worked out by hand from ATTRS.
EXPECTED_POOLED = {
    "sumpos": [[0.0, 0.0], [4.0, 0.0]],
    "sumabs": [[2.0, 0.0], [4.0, 5.0]],
    "l1norm": [[4.0, 4.0], [4.0, 5.0]],
    "maxnorm": [[3.0, 2.0], [3.0, 4.0]],
    "l2norm": [[10**0.5, 8**0.5], [10**0.5, 17**0.5]],
    "l2normsq": [[10.0, 8.0], [10.0, 17.0]],
    "possum": [[1.0, 2.0], [4.0, 0.0]],
    "posmaxnorm": [[1.0, 2.0], [3.0, 0.0]],
    "posl2norm": [[1.0, 2.0], [10**0.5, 0.0]],
    "posl2normsq": [[1.0, 4.0], [10.0, 0.0]],
}


class TestPoolingFunctions:
    def test_registry_lists_exactly_the_expected_methods(self):
        assert set(POOLING_FUNCTIONS_FOR_IMAGE) == set(EXPECTED_POOLED)
        assert POOLING_FUNCTIONS_FOR_TEXT == POOLING_FUNCTIONS_FOR_IMAGE

    @pytest.mark.parametrize("method", sorted(EXPECTED_POOLED))
    def test_function_matches_hand_computed_values(self, method):
        pooled = getattr(postprocess, method)(ATTRS, channel_dim=1)
        assert torch.allclose(pooled, torch.tensor([EXPECTED_POOLED[method]]))

    @pytest.mark.parametrize("method", sorted(EXPECTED_POOLED))
    def test_registered_class_matches_its_function(self, method):
        pooling_fn = POOLING_FUNCTIONS_FOR_IMAGE[method](channel_dim=1)
        assert pooling_fn.channel_dim == 1
        assert torch.equal(pooling_fn(ATTRS), getattr(postprocess, method)(ATTRS, 1))

    @pytest.mark.parametrize("method", sorted(EXPECTED_POOLED))
    def test_pooling_removes_the_channel_dimension(self, method):
        attrs = torch.randn(2, 3, 5, 4)
        assert POOLING_FUNCTIONS[method](channel_dim=1)(attrs).shape == (2, 5, 4)

    @pytest.mark.parametrize("method", sorted(EXPECTED_POOLED))
    def test_negative_channel_dim_counts_from_the_end(self, method):
        # Text attributions are (batch, tokens, embedding) with channel_dim=-1.
        attrs = torch.randn(2, 6, 4)
        pooling = POOLING_FUNCTIONS[method]
        assert torch.equal(pooling(channel_dim=-1)(attrs), pooling(channel_dim=2)(attrs))

    @pytest.mark.parametrize("method", sorted(EXPECTED_POOLED))
    def test_pooled_maps_are_non_negative(self, method):
        attrs = torch.randn(3, 3, 4, 4)
        assert (POOLING_FUNCTIONS[method](channel_dim=1)(attrs) >= 0).all()

    def test_relations_between_pooling_functions(self):
        attrs = torch.randn(3, 3, 4, 4)
        pool = {name: fn(channel_dim=1)(attrs) for name, fn in POOLING_FUNCTIONS_FOR_IMAGE.items()}

        assert (pool["sumpos"] <= pool["sumabs"]).all()
        assert (pool["sumabs"] <= pool["l1norm"] + 1e-6).all()
        assert (pool["possum"] <= pool["l1norm"] + 1e-6).all()
        assert (pool["maxnorm"] <= pool["l2norm"] + 1e-6).all()
        assert torch.allclose(pool["l2norm"] ** 2, pool["l2normsq"], atol=1e-5)
        assert torch.allclose(pool["posl2norm"] ** 2, pool["posl2normsq"], atol=1e-5)

    def test_time_series_keeps_attributions_as_they_are(self):
        assert POOLING_FUNCTIONS_FOR_TIME_SERIES == {"identity": Identity}
        attrs = torch.randn(2, 1, 24)
        assert Identity()(attrs) is attrs
        # The modality passes its default keyword arguments to every function.
        assert Identity(channel_dim=-1)(attrs) is attrs


class TestMinMax:
    def test_scales_each_sample_to_the_unit_interval(self):
        scaled = minmax(torch.randn(3, 4, 5))
        assert torch.allclose(scaled.amin((1, 2)), torch.zeros(3))
        assert torch.allclose(scaled.amax((1, 2)), torch.ones(3))

    def test_known_values(self):
        scaled = minmax(torch.tensor([[[2.0, 4.0], [6.0, 10.0]]]))
        assert torch.allclose(scaled, torch.tensor([[[0.0, 0.25], [0.5, 1.0]]]))

    def test_keeps_the_order_of_values(self):
        attrs = torch.randn(2, 4, 4)
        assert torch.equal(minmax(attrs).flatten(1).argsort(1), attrs.flatten(1).argsort(1))

    def test_samples_are_scaled_independently(self):
        attrs = torch.randn(3, 4, 4) * torch.tensor([1.0, 10.0, 100.0]).view(3, 1, 1)
        scaled = minmax(attrs)
        for index in range(3):
            assert torch.allclose(scaled[index], minmax(attrs[index : index + 1])[0])

    def test_is_invariant_to_positive_scale_and_shift(self):
        attrs = torch.randn(2, 4, 4)
        assert torch.allclose(minmax(3.0 * attrs + 7.0), minmax(attrs), atol=1e-5)

    def test_a_constant_map_becomes_zeros(self):
        # There is no range to scale by, and no value stands out.
        assert torch.equal(minmax(torch.ones(2, 4, 4)), torch.zeros(2, 4, 4))

    def test_a_constant_map_does_not_affect_the_other_samples(self):
        attrs = torch.stack([torch.ones(4, 4), torch.arange(16.0).view(4, 4)])
        scaled = minmax(attrs)

        assert torch.equal(scaled[0], torch.zeros(4, 4))
        assert torch.allclose(scaled[1], torch.arange(16.0).view(4, 4) / 15.0)

    def test_registries(self):
        assert NORMALIZATION_FUNCTIONS_FOR_IMAGE == {"minmax": MinMax, "identity": Identity}
        assert NORMALIZATION_FUNCTIONS_FOR_TEXT == NORMALIZATION_FUNCTIONS_FOR_IMAGE
        assert NORMALIZATION_FUNCTIONS_FOR_TIME_SERIES == {"identity": Identity}
        assert torch.equal(MinMax()(ATTRS), minmax(ATTRS))


class TestPostProcessor:
    def test_pools_first_and_then_normalizes(self):
        attrs = torch.randn(2, 3, 4, 4)
        postprocessor = PostProcessor.from_name("l1norm", "minmax", channel_dim=1)
        assert torch.equal(postprocessor(attrs), minmax(postprocess.l1norm(attrs, 1)))

    def test_from_name_builds_the_named_functions(self):
        postprocessor = PostProcessor.from_name("sumpos", "identity", channel_dim=1)
        assert isinstance(postprocessor.pooling_fn, SumPos)
        assert isinstance(postprocessor.normalization_fn, Identity)
        assert torch.equal(postprocessor(ATTRS), torch.tensor([EXPECTED_POOLED["sumpos"]]))

    @pytest.mark.parametrize(
        "pooling, normalization", [("nope", "minmax"), ("sumpos", "nope")]
    )
    def test_from_name_rejects_unknown_methods(self, pooling, normalization):
        with pytest.raises(KeyError):
            PostProcessor.from_name(pooling, normalization, channel_dim=1)

    def test_repr_names_both_steps(self):
        postprocessor = PostProcessor.from_name("sumpos", "minmax", channel_dim=1)
        assert repr(postprocessor) == (
            "PostProcessor(pooling_fn=SumPos(channel_dim=1), normalization_fn=MinMax())"
        )

    def test_tunables_are_the_two_steps(self):
        tunables = PostProcessor.from_name("sumpos", "minmax", 1).get_tunables()
        assert set(tunables) == {"pooling_fn", "normalization_fn"}
        assert tunables["pooling_fn"][0] is postprocess.PoolingFunction
        assert tunables["normalization_fn"][0] is postprocess.NormalizationFunction

    def test_set_kwargs_returns_a_modified_copy(self):
        original = PostProcessor.from_name("sumpos", "minmax", channel_dim=1)
        changed = original.set_kwargs(normalization_fn=Identity())

        assert changed is not original
        assert isinstance(changed.normalization_fn, Identity)
        assert isinstance(original.normalization_fn, MinMax)
        assert changed.pooling_fn is original.pooling_fn

    def test_set_kwargs_ignores_unknown_attributes(self):
        changed = PostProcessor.from_name("sumpos", "minmax", 1).set_kwargs(unknown=1)
        assert not hasattr(changed, "unknown")
