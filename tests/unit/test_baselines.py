"""Unit tests for the baseline functions."""

import pytest
import torch

from pnpxai.explainers.utils.baselines import (
    BASELINE_FUNCTIONS_FOR_IMAGE,
    BASELINE_FUNCTIONS_FOR_TEXT,
    BASELINE_FUNCTIONS_FOR_TIME_SERIES,
    BaselineFunction,
    GaussianBlurBaselineFunction,
    InvertBaselineFunction,
    MeanBaselineFunction,
    TokenBaselineFunction,
    ZeroBaselineFunction,
)


class TestZeroBaseline:
    def test_returns_zeros_like_the_input(self):
        inputs = torch.randn(2, 3, 4, 4, dtype=torch.float64)
        baseline = ZeroBaselineFunction()(inputs)

        assert baseline.shape == inputs.shape and baseline.dtype == inputs.dtype
        assert not baseline.any()

    def test_does_not_change_the_input(self):
        inputs = torch.ones(1, 3, 2, 2)
        ZeroBaselineFunction()(inputs)
        assert torch.equal(inputs, torch.ones(1, 3, 2, 2))


class TestMeanBaseline:
    @pytest.mark.parametrize("dim", [1, 2, -1])
    def test_repeats_the_mean_along_the_dimension(self, dim):
        inputs = torch.arange(24.0).view(2, 3, 4)
        baseline = MeanBaselineFunction(dim=dim)(inputs)

        assert baseline.shape == inputs.shape
        assert torch.allclose(baseline, inputs.mean(dim, keepdim=True).expand_as(inputs))

    def test_requires_a_dimension(self):
        with pytest.raises(TypeError):
            MeanBaselineFunction()


class TestInvertBaseline:
    def test_inverts_a_unit_range_image(self):
        inputs = torch.rand(2, 3, 4, 4)
        assert torch.allclose(InvertBaselineFunction()(inputs), 1.0 - inputs)

    def test_inverting_twice_restores_the_image(self):
        inputs = torch.rand(1, 3, 4, 4)
        invert = InvertBaselineFunction()
        assert torch.allclose(invert(invert(inputs)), inputs, atol=1e-6)


class TestGaussianBlurBaseline:
    def test_keeps_the_shape(self):
        inputs = torch.randn(2, 3, 8, 8)
        assert GaussianBlurBaselineFunction()(inputs).shape == inputs.shape

    def test_leaves_a_flat_image_unchanged(self):
        inputs = torch.full((1, 3, 8, 8), 0.5)
        assert torch.allclose(GaussianBlurBaselineFunction()(inputs), inputs, atol=1e-6)

    def test_smooths_noise(self):
        inputs = torch.randn(1, 3, 16, 16)
        blurred = GaussianBlurBaselineFunction(sigma_x=1.0, sigma_y=1.0)(inputs)
        assert blurred.var() < inputs.var()

    def test_stores_its_parameters_and_lists_them_as_tunables(self):
        blur = GaussianBlurBaselineFunction(kernel_size_x=5, sigma_y=1.5)
        assert (blur.kernel_size_x, blur.kernel_size_y) == (5, 3)
        assert (blur.sigma_x, blur.sigma_y) == (0.5, 1.5)
        assert set(blur.get_tunables()) == {
            "kernel_size_x",
            "kernel_size_y",
            "sigma_x",
            "sigma_y",
        }


class TestTokenBaseline:
    def test_fills_with_the_token_id(self):
        input_ids = torch.tensor([[5, 9, 2], [7, 1, 1]])
        baseline = TokenBaselineFunction(token_id=3)(input_ids)

        assert baseline.dtype == torch.long
        assert torch.equal(baseline, torch.full((2, 3), 3))


class TestFromMethod:
    @pytest.mark.parametrize(
        "method, kwargs, expected_type",
        [
            ("zeros", {}, ZeroBaselineFunction),
            ("mean", {"dim": 1}, MeanBaselineFunction),
            ("invert", {}, InvertBaselineFunction),
            ("gaussian_blur", {"sigma_x": 2.0}, GaussianBlurBaselineFunction),
            ("token", {"token_id": 4}, TokenBaselineFunction),
        ],
    )
    def test_builds_the_named_function(self, method, kwargs, expected_type):
        baseline_fn = BaselineFunction.from_method(method, **kwargs)
        assert type(baseline_fn) is expected_type
        for name, value in kwargs.items():
            assert getattr(baseline_fn, name) == value

    def test_rejects_an_unknown_method(self):
        with pytest.raises(ValueError):
            BaselineFunction.from_method("no_such_baseline")

    @pytest.mark.parametrize("method", ["zeros", "invert", "gaussian_blur"])
    def test_ignores_keyword_arguments_meant_for_other_baselines(self, method):
        # A modality passes one set of default keyword arguments to whichever
        # baseline is selected, so each one has to tolerate the others' names.
        BaselineFunction.from_method(method, dim=1, token_id=0)


class TestRegistries:
    def test_each_modality_offers_its_baselines(self):
        assert set(BASELINE_FUNCTIONS_FOR_IMAGE) == {"zeros", "mean", "invert", "gaussian_blur"}
        assert set(BASELINE_FUNCTIONS_FOR_TEXT) == {"token"}
        assert set(BASELINE_FUNCTIONS_FOR_TIME_SERIES) == {"zeros", "mean"}

    def test_functions_copy_without_sharing_changes(self):
        original = GaussianBlurBaselineFunction(sigma_x=0.5)
        changed = original.set_kwargs(sigma_x=1.5)
        assert changed is not original
        assert (original.sigma_x, changed.sigma_x) == (0.5, 1.5)
