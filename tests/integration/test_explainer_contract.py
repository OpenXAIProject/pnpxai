"""Integration tests: the contract every explainer has to keep on a real model.

The explainers wrap other libraries (Captum, zennit) or a rule engine, so these
tests run each one on a small CNN and check what the rest of the framework
relies on: the shape of the result, no side effects on the model or the input,
and reproducibility.
"""

import pytest
import torch

from pnpxai.explainers import (
    GradCam,
    Gradient,
    GradientXInput,
    GuidedGradCam,
    IntegratedGradients,
    KernelShap,
    Lime,
    LRPEpsilonAlpha2Beta1,
    LRPEpsilonGammaBox,
    LRPEpsilonPlus,
    LRPUniformEpsilon,
    RAP,
    SmoothGrad,
    VarGrad,
)
from pnpxai.explainers.errors import NoCamTargetLayerAndNotTraceableError
from tests.toy_models import SmallCNN, linear_classifier, n_hooks, quadrant_images

# The explainers that the recommender offers for a convolutional image model.
CNN_EXPLAINERS = (
    GradCam,
    GuidedGradCam,
    Gradient,
    GradientXInput,
    SmoothGrad,
    VarGrad,
    IntegratedGradients,
    LRPUniformEpsilon,
    LRPEpsilonPlus,
    LRPEpsilonGammaBox,
    LRPEpsilonAlpha2Beta1,
    RAP,
    KernelShap,
    Lime,
)
STOCHASTIC = (SmoothGrad, VarGrad, KernelShap, Lime)
DETERMINISTIC = tuple(explainer for explainer in CNN_EXPLAINERS if explainer not in STOCHASTIC)

# Different values of one tunable parameter for each explainer that has any.
TUNED = {
    GradCam: {"interpolate_mode": "bicubic"},
    GuidedGradCam: {"interpolate_mode": "area"},
    SmoothGrad: {"n_iter": 5, "noise_level": 0.3},
    VarGrad: {"n_iter": 5},
    IntegratedGradients: {"n_steps": 5},
    LRPUniformEpsilon: {"epsilon": 0.5},
    LRPEpsilonPlus: {"epsilon": 0.5},
    LRPEpsilonGammaBox: {"gamma": 0.5},
    LRPEpsilonAlpha2Beta1: {"epsilon": 0.5},
    KernelShap: {"n_samples": 10},
    Lime: {"n_samples": 10},
}


def name_of(explainer_type):
    return explainer_type.__name__


def with_known_defects(explainers, affected, reason, raises=AssertionError):
    """Parametrize over explainers, marking the affected ones as expected failures."""
    return pytest.mark.parametrize(
        "explainer_type",
        [
            pytest.param(
                explainer,
                id=name_of(explainer),
                marks=pytest.mark.xfail(strict=True, raises=raises, reason=reason)
                if explainer in affected
                else (),
            )
            for explainer in explainers
        ],
    )


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SmallCNN().eval()


@pytest.fixture
def images():
    return quadrant_images(4)


@pytest.fixture
def targets(model, images):
    return model(images).argmax(-1)


@pytest.mark.parametrize("explainer_type", CNN_EXPLAINERS, ids=name_of)
class TestEveryExplainer:
    def test_returns_one_finite_map_per_input(self, explainer_type, model, images, targets):
        attributions = explainer_type(model).attribute(images, targets)

        # Grad-CAM gives one channel; the others attribute every input channel.
        channels = 1 if explainer_type is GradCam else 3
        assert attributions.shape == (4, channels, 16, 16)
        assert attributions.is_floating_point() and attributions.isfinite().all()
        assert attributions.device == images.device

    def test_accepts_one_integer_target_for_the_whole_batch(
        self, explainer_type, model, images
    ):
        attributions = explainer_type(model).attribute(images[:2], 1)
        assert attributions.shape[0] == 2 and attributions.isfinite().all()

    def test_leaves_the_model_as_it_was(self, explainer_type, model, images, targets):
        state_before = {name: value.clone() for name, value in model.state_dict().items()}
        hooks_before = n_hooks(model)

        explainer_type(model).attribute(images, targets)

        assert not model.training
        assert n_hooks(model) == hooks_before
        assert all(parameter.grad is None for parameter in model.parameters())
        assert all(
            torch.equal(state_before[name], value) for name, value in model.state_dict().items()
        )

    def test_does_not_change_the_input(self, explainer_type, model, images, targets):
        before = images.clone()

        explainer_type(model).attribute(images, targets)

        assert torch.equal(images, before)
        assert not images.requires_grad and images.grad is None

    def test_is_reproducible_under_a_fixed_seed(self, explainer_type, model, images, targets):
        torch.manual_seed(7)
        first = explainer_type(model).attribute(images, targets)
        torch.manual_seed(7)
        second = explainer_type(model).attribute(images, targets)

        assert torch.equal(first, second)


@pytest.mark.parametrize("explainer_type", DETERMINISTIC, ids=name_of)
class TestDeterministicExplainers:
    def test_repeated_calls_agree_without_reseeding(self, explainer_type, model, images, targets):
        explainer = explainer_type(model)
        first = explainer.attribute(images, targets)
        assert torch.equal(first, explainer.attribute(images, targets))

    def test_a_batch_equals_its_samples_explained_one_by_one(
        self, explainer_type, model, images, targets
    ):
        explainer = explainer_type(model)
        batched = explainer.attribute(images, targets)
        one_by_one = torch.cat(
            [explainer.attribute(images[i : i + 1], targets[i : i + 1]) for i in range(4)]
        )
        assert torch.allclose(batched, one_by_one, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("explainer_type", STOCHASTIC, ids=name_of)
def test_stochastic_explainers_depend_on_the_seed(explainer_type, model, images, targets):
    torch.manual_seed(1)
    first = explainer_type(model).attribute(images, targets)
    torch.manual_seed(2)
    second = explainer_type(model).attribute(images, targets)

    assert not torch.equal(first, second)


@with_known_defects(
    CNN_EXPLAINERS,
    affected=(RAP,),
    reason="Known defect: RAP explains the predicted class and ignores the targets argument.",
)
def test_the_explanation_depends_on_the_target(explainer_type, model, images):
    explainer = explainer_type(model)
    torch.manual_seed(3)
    for_class_0 = explainer.attribute(images, torch.zeros(4, dtype=torch.long))
    torch.manual_seed(3)
    for_class_1 = explainer.attribute(images, torch.ones(4, dtype=torch.long))

    assert not torch.allclose(for_class_0, for_class_1)


@with_known_defects(
    CNN_EXPLAINERS,
    affected=(GradCam, GuidedGradCam, GradientXInput, RAP),
    reason="Known defect: the returned attributions are still attached to the autograd graph.",
)
def test_attributions_are_detached(explainer_type, model, images, targets):
    assert not explainer_type(model).attribute(images, targets).requires_grad


@with_known_defects(
    CNN_EXPLAINERS,
    affected=(IntegratedGradients,),
    reason="Known defect: IntegratedGradients returns float64 maps for float32 inputs.",
)
def test_attributions_keep_the_input_dtype(explainer_type, model, images, targets):
    assert explainer_type(model).attribute(images, targets).dtype == images.dtype


CAM_EXPLAINERS = (GradCam, GuidedGradCam)
GRAD_CAM_IGNORES_ITS_LAYER = (
    "Known defect: GradCam.attribute searches for the target layer itself instead of "
    "reading its layer property, so set_target_layer has no effect and a model "
    "without a convolution does not get the explanatory error."
)


class TestCamTargetLayer:
    @pytest.mark.parametrize(
        "explainer_type",
        [
            pytest.param(
                GradCam,
                marks=pytest.mark.xfail(
                    strict=True,
                    raises=NoCamTargetLayerAndNotTraceableError,
                    reason="Known defect: GradCam never initialises the attribute behind "
                    "its layer property, so reading the property always fails.",
                ),
            ),
            GuidedGradCam,
        ],
        ids=name_of,
    )
    def test_defaults_to_the_layer_before_the_last_pool(self, explainer_type, model):
        assert explainer_type(model).layer is model.relu2

    @with_known_defects(CAM_EXPLAINERS, affected=(GradCam,), reason=GRAD_CAM_IGNORES_ITS_LAYER)
    def test_a_layer_set_by_the_user_changes_the_explanation(
        self, explainer_type, model, images, targets
    ):
        explainer = explainer_type(model)
        earlier = explainer.set_target_layer(model.relu1)

        assert earlier is not explainer and earlier.layer is model.relu1
        assert not torch.allclose(
            earlier.attribute(images, targets), explainer.attribute(images, targets)
        )

    @with_known_defects(CAM_EXPLAINERS, affected=(GradCam,), reason=GRAD_CAM_IGNORES_ITS_LAYER)
    def test_a_model_without_convolution_is_told_to_set_the_layer(self, explainer_type):
        flat_model = linear_classifier().eval()
        inputs, targets = torch.randn(2, 3, 8, 8), torch.tensor([0, 1])

        with pytest.raises(NoCamTargetLayerAndNotTraceableError):
            try:
                explainer_type(flat_model).attribute(inputs, targets)
            except StopIteration:
                # Re-raised as an assertion: a StopIteration that leaves a test
                # breaks the generators pytest runs the test in.
                raise AssertionError("a bare StopIteration left the explainer") from None


@pytest.mark.parametrize("explainer_type", sorted(TUNED, key=name_of), ids=name_of)
class TestTunables:
    def test_tuned_values_are_declared_as_tunables(self, explainer_type, model):
        assert set(TUNED[explainer_type]) <= set(explainer_type(model).get_tunables())

    def test_set_kwargs_gives_a_working_copy(self, explainer_type, model, images, targets):
        explainer = explainer_type(model)
        tuned = explainer.set_kwargs(**TUNED[explainer_type])

        assert tuned is not explainer and tuned.model is model
        for name, value in TUNED[explainer_type].items():
            assert getattr(tuned, name) == value and getattr(explainer, name) != value
        assert tuned.attribute(images, targets).shape == explainer.attribute(images, targets).shape


# Guided Grad-CAM is left out: its two interpolation modes, "nearest" and
# "area", coincide when a map is upsampled by a whole factor, as it is here.
@with_known_defects(
    sorted(set(TUNED) - {GuidedGradCam}, key=name_of),
    affected=(LRPUniformEpsilon, LRPEpsilonPlus, LRPEpsilonGammaBox, LRPEpsilonAlpha2Beta1),
    reason="Known defect: LRP builds its zennit composite in the constructor, so parameters "
    "changed with set_kwargs, as the optimizer does, have no effect.",
)
def test_a_tuned_parameter_changes_the_explanation(explainer_type, model, images, targets):
    torch.manual_seed(4)
    default = explainer_type(model).attribute(images, targets)
    torch.manual_seed(4)
    tuned = explainer_type(model).set_kwargs(**TUNED[explainer_type]).attribute(images, targets)

    assert not torch.allclose(default, tuned)


@pytest.mark.parametrize(
    "explainer_type, kwargs",
    [
        (LRPUniformEpsilon, {"epsilon": 0.9}),
        (LRPEpsilonPlus, {"epsilon": 0.9}),
        (LRPEpsilonGammaBox, {"gamma": 0.9}),
        (LRPEpsilonAlpha2Beta1, {"epsilon": 0.9}),
    ],
    ids=lambda value: name_of(value) if isinstance(value, type) else "",
)
def test_lrp_parameters_take_effect_through_the_constructor(
    explainer_type, kwargs, model, images, targets
):
    default = explainer_type(model).attribute(images, targets)
    configured = explainer_type(model, **kwargs).attribute(images, targets)

    assert not torch.allclose(default, configured)


@pytest.mark.parametrize("explainer_type", [Gradient, GradientXInput, RAP], ids=name_of)
def test_explainers_without_tunables_say_so(explainer_type, model):
    assert explainer_type(model).get_tunables() == {}
