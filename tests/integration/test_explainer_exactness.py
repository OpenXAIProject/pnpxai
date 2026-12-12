"""Integration tests: explainers checked against values that are known exactly.

For a linear model ``f(x) = Wx + b`` the gradient of class ``t`` is the row
``W[t]``, and the contribution of each input is ``W[t] * x``. For a ReLU
network without biases, the output is homogeneous in the input, which ties
LRP with a vanishing epsilon to gradient times input. These identities turn
"it returns something" into "it returns the right thing".
"""

import warnings

import pytest
import torch
from torch import nn
from zennit.composites import LayerMapComposite

from pnpxai.explainers import (
    AttentionRollout,
    Gradient,
    GradientXInput,
    IntegratedGradients,
    KernelShap,
    Lime,
    LRPEpsilonGammaBox,
    LRPEpsilonPlus,
    LRPUniformEpsilon,
    RAP,
    SmoothGrad,
    TransformerAttribution,
    UCAG,
    VarGrad,
)
from pnpxai.explainers.attentions.module_converters import default_attention_converters
from pnpxai.explainers.utils.baselines import (
    InvertBaselineFunction,
    MeanBaselineFunction,
    ZeroBaselineFunction,
)
from pnpxai.explainers.utils.feature_masks import FeatureMaskFunction
from tests.toy_models import (
    VOCAB_SIZE,
    SmallCNN,
    TinyViT,
    linear_classifier,
    quadrant_images,
    random_token_ids,
)

SHAPE = (3, 8, 8)


class BagOfEmbeddings(nn.Module):
    """A text classifier that is linear in its token embeddings."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, 6)
        self.fc = nn.Linear(6, 2)

    def forward(self, input_ids):
        return self.fc(self.embedding(input_ids).mean(1))


class Quadrants(FeatureMaskFunction):
    """A fixed feature mask: the four quadrants of the image."""

    def __call__(self, inputs):
        batch, _, height, width = inputs.shape
        mask = torch.zeros(height, width, dtype=torch.long)
        mask[: height // 2, width // 2 :] = 1
        mask[height // 2 :, : width // 2] = 2
        mask[height // 2 :, width // 2 :] = 3
        return mask.expand(batch, height, width).clone()


@pytest.fixture
def linear_model():
    torch.manual_seed(0)
    return linear_classifier(SHAPE).eval()


@pytest.fixture
def inputs():
    return torch.randn(4, *SHAPE)


@pytest.fixture
def targets():
    return torch.tensor([0, 1, 2, 1])


@pytest.fixture
def weights(linear_model, targets):
    """The row of the weight matrix for each sample's target, in input shape."""
    return linear_model[1].weight.detach()[targets].view(4, *SHAPE)


class TestLinearModel:
    def test_gradient_is_the_weight_row(self, linear_model, inputs, targets, weights):
        attributions = Gradient(linear_model).attribute(inputs, targets)
        assert torch.allclose(attributions, weights, atol=1e-7)

    def test_gradient_times_input(self, linear_model, inputs, targets, weights):
        attributions = GradientXInput(linear_model).attribute(inputs, targets)
        assert torch.allclose(attributions, weights * inputs, atol=1e-7)

    @pytest.mark.parametrize(
        "baseline_fn",
        [ZeroBaselineFunction(), MeanBaselineFunction(dim=1), InvertBaselineFunction()],
        ids=["zeros", "mean", "invert"],
    )
    def test_integrated_gradients_is_exact_for_any_baseline(
        self, linear_model, inputs, targets, weights, baseline_fn
    ):
        attributions = IntegratedGradients(linear_model, baseline_fn=baseline_fn).attribute(
            inputs, targets
        )
        expected = weights * (inputs - baseline_fn(inputs))
        assert torch.allclose(attributions.float(), expected, atol=1e-6)

    def test_integrated_gradients_is_complete(self, linear_model, inputs, targets):
        attributions = IntegratedGradients(linear_model).attribute(inputs, targets)
        outputs = linear_model(inputs) - linear_model(torch.zeros_like(inputs))
        difference = outputs[torch.arange(4), targets].detach()

        assert torch.allclose(attributions.flatten(1).sum(1).float(), difference, atol=1e-5)

    def test_smooth_grad_of_a_constant_gradient_is_that_gradient(
        self, linear_model, inputs, targets, weights
    ):
        attributions = SmoothGrad(linear_model, noise_level=0.5).attribute(inputs, targets)
        assert torch.allclose(attributions, weights, atol=1e-6)

    def test_var_grad_of_a_constant_gradient_is_zero(self, linear_model, inputs, targets):
        attributions = VarGrad(linear_model).attribute(inputs, targets)
        assert torch.allclose(attributions, torch.zeros_like(attributions), atol=1e-6)

    def test_var_grad_at_a_layer_of_a_constant_gradient_is_zero(self):
        # Embedding, mean over tokens, linear head: the gradient with respect
        # to the embeddings is the same for every noisy copy of them.
        model = BagOfEmbeddings().eval()
        attributions = VarGrad(model, layer=model.embedding).attribute(
            random_token_ids(3), torch.tensor([0, 1, 0])
        )
        assert torch.allclose(attributions, torch.zeros_like(attributions), atol=1e-6)

    def test_kernel_shap_recovers_the_shapley_value_of_each_segment(
        self, linear_model, inputs, targets, weights
    ):
        # The model is linear in the segment mask, so the regression is exact:
        # each segment's value is the sum of its pixels' contributions.
        attributions = KernelShap(linear_model, feature_mask_fn=Quadrants()).attribute(
            inputs, targets
        )
        mask = Quadrants()(inputs)
        contributions = weights * inputs

        for sample in range(4):
            for segment in range(4):
                selected = mask[sample] == segment
                shapley_value = contributions[sample][:, selected].sum()
                assert torch.allclose(
                    attributions[sample][:, selected],
                    shapley_value.expand(3, int(selected.sum())),
                    atol=1e-4,
                )

    @pytest.mark.parametrize("explainer_type", [KernelShap, Lime], ids=["KernelShap", "Lime"])
    def test_segment_explainers_give_one_value_per_segment(
        self, explainer_type, linear_model, inputs, targets
    ):
        attributions = explainer_type(linear_model, feature_mask_fn=Quadrants()).attribute(
            inputs, targets
        )
        mask = Quadrants()(inputs)

        for sample in range(4):
            for segment in range(4):
                values = attributions[sample][:, mask[sample] == segment]
                assert torch.allclose(values, values[0, 0].expand_as(values), atol=1e-6)


def test_var_grad_is_a_variance_and_so_never_negative():
    torch.manual_seed(0)
    model, images = SmallCNN().eval(), quadrant_images(4)

    attributions = VarGrad(model, noise_level=0.5).attribute(images, model(images).argmax(-1))

    assert (attributions >= 0).all() and (attributions > 0).any()


class TestBiasFreeReluNetwork:
    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        return SmallCNN(bias=False).eval()

    @pytest.fixture
    def images(self):
        return quadrant_images(4)

    @pytest.fixture
    def predictions(self, model, images):
        return model(images).argmax(-1)

    def test_lrp_with_a_vanishing_epsilon_is_normalized_gradient_times_input(
        self, model, images, predictions
    ):
        outputs = model(images)[torch.arange(4), predictions].detach()
        expected = GradientXInput(model).attribute(images, predictions).detach() / outputs.view(
            4, 1, 1, 1
        )

        attributions = LRPUniformEpsilon(model, epsilon=1e-9).attribute(images, predictions)

        assert torch.allclose(attributions, expected, atol=1e-5)

    @pytest.mark.parametrize(
        "explainer_type, kwargs",
        [
            (LRPUniformEpsilon, {"epsilon": 1e-9}),
            (LRPEpsilonPlus, {}),
            (LRPEpsilonGammaBox, {}),
        ],
        ids=["LRPUniformEpsilon", "LRPEpsilonPlus", "LRPEpsilonGammaBox"],
    )
    def test_lrp_conserves_the_unit_relevance_it_starts_from(
        self, explainer_type, kwargs, model, images, predictions
    ):
        attributions = explainer_type(model, **kwargs).attribute(images, predictions)
        assert torch.allclose(attributions.flatten(1).sum(1), torch.ones(4), atol=1e-3)

    def test_a_larger_epsilon_absorbs_relevance(self, model, images, predictions):
        absorbed = LRPUniformEpsilon(model, epsilon=1.0).attribute(images, predictions)
        assert (absorbed.flatten(1).sum(1).abs() < 1.0).all()

    def test_rap_supports_a_head_without_bias(self, model, images, predictions):
        assert RAP(model).attribute(images, predictions).shape == images.shape


class TestRAPOperations:
    """RAP propagates relevance through the traced graph of the model, one
    operation at a time.
    """

    ROWS, COLUMNS, N_CLASSES = 4, 6, 3

    class TransposedThenFlattened(nn.Module):
        def __init__(self, n_features, n_classes):
            super().__init__()
            self.fc = nn.Linear(n_features, n_classes)

        def forward(self, x):
            return self.fc(x.transpose(1, 2).flatten(1))

    class Flattened(nn.Module):
        def __init__(self, n_features, n_classes):
            super().__init__()
            self.fc = nn.Linear(n_features, n_classes)

        def forward(self, x):
            return self.fc(x.flatten(1))

    class WithTanh(nn.Module):
        def __init__(self, n_features, n_classes, as_module):
            super().__init__()
            self.activation = nn.Tanh() if as_module else torch.tanh
            self.fc = nn.Linear(n_features, n_classes)

        def forward(self, x):
            return self.fc(self.activation(x).flatten(1))

    @pytest.fixture
    def inputs(self):
        return torch.randn(5, self.ROWS, self.COLUMNS)

    def test_relevance_follows_a_transpose(self, inputs):
        # Two models that compute the same function: one transposes its input,
        # the other has the columns of its weight reordered instead.
        n_features = self.ROWS * self.COLUMNS
        transposing = self.TransposedThenFlattened(n_features, self.N_CLASSES).eval()
        plain = self.Flattened(n_features, self.N_CLASSES).eval()
        with torch.no_grad():
            plain.fc.bias.copy_(transposing.fc.bias)
            plain.fc.weight.copy_(
                transposing.fc.weight.view(self.N_CLASSES, self.COLUMNS, self.ROWS)
                .transpose(1, 2)
                .reshape(self.N_CLASSES, n_features)
            )
        targets = plain(inputs).argmax(-1)
        assert torch.allclose(transposing(inputs), plain(inputs), atol=1e-6)

        attributions = RAP(transposing).attribute(inputs, targets)

        assert torch.allclose(attributions, RAP(plain).attribute(inputs, targets), atol=1e-5)
        assert attributions.abs().sum() > 0

    @pytest.mark.parametrize(
        "as_module, operation", [(False, "tanh"), (True, "Tanh")], ids=["function", "module"]
    )
    def test_an_operation_without_a_rule_is_named(self, inputs, as_module, operation):
        model = self.WithTanh(self.ROWS * self.COLUMNS, self.N_CLASSES, as_module).eval()
        explainer = RAP(model)

        with pytest.warns(UserWarning, match="could not propagate relevance"):
            with pytest.raises(NotImplementedError, match=f"operation '{operation}'"):
                explainer.attribute(inputs, model(inputs).argmax(-1))


class TestUCAGCropSize:
    """UCAG explains crops of an image, which it enlarges by ``alpha``. With the
    defaults a 16-pixel image gives 8-pixel crops, enlarged to 20 pixels.
    """

    @pytest.fixture
    def images(self):
        return quadrant_images(2)

    @staticmethod
    def sizes_given_to(model):
        sizes = set()
        model.register_forward_pre_hook(lambda module, args: sizes.add(tuple(args[0].shape[-2:])))
        return sizes

    def test_a_model_of_any_input_size_gets_the_enlargement_asked_for(self, images):
        model = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(4, 3),
        ).eval()
        sizes = self.sizes_given_to(model)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            UCAG(model).attribute(images, 0)

        assert sizes == {(20, 20)}

    def test_a_model_of_one_input_size_gets_crops_of_that_size(self, images):
        # The linear layer of SmallCNN fits 16-pixel images only.
        model = SmallCNN().eval()
        sizes = self.sizes_given_to(model)

        with pytest.warns(UserWarning, match="input size 16x16, not to 20x20"):
            attributions = UCAG(model).attribute(images, 0)

        # The model is asked once whether it accepts the enlarged size.
        assert sizes == {(20, 20), (16, 16)}
        assert attributions.shape == (2, 1, 16, 16) and attributions.isfinite().all()
        # An alpha of 2 enlarges the 8-pixel crops to the input size as well.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert torch.equal(attributions, UCAG(model, alpha=2.0).attribute(images, 0))

    def test_a_view_to_a_fixed_width_counts_as_one_input_size(self, images):
        class Viewed(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 1)
                self.relu = nn.ReLU()
                self.fc = nn.Linear(4 * 16 * 16, 3)

            def forward(self, x):
                return self.fc(self.relu(self.conv(x)).view(-1, 4 * 16 * 16))

        # A 32-pixel crop holds four times the features of a 16-pixel image:
        # the view does not fail and gives four samples for one crop.
        model = Viewed().eval()
        assert model(torch.zeros(1, 3, 32, 32)).shape == (4, 3)

        with pytest.warns(UserWarning, match="input size 16x16, not to 32x32"):
            attributions = UCAG(model, layer=model.relu, alpha=4.0).attribute(images, 0)

        assert attributions.shape == (2, 1, 16, 16) and attributions.isfinite().all()

    def test_the_error_of_a_model_that_fails_at_every_size_is_raised(self, images):
        class Failing(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, 1)

            def forward(self, x):
                raise RuntimeError("this model fails")

        model = Failing().eval()

        with pytest.warns(UserWarning, match="does not accept that size"):
            with pytest.raises(RuntimeError, match="this model fails"):
                UCAG(model, layer=model.conv).attribute(images, 0)


class TestIntegratedGradientsOnCNN:
    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        return SmallCNN().eval()

    def completeness_error(self, model, n_steps):
        images = quadrant_images(4)
        targets = model(images).argmax(-1)
        attributions = IntegratedGradients(model, n_steps=n_steps).attribute(images, targets)
        outputs = model(images) - model(torch.zeros_like(images))
        difference = outputs[torch.arange(4), targets].detach()
        return (attributions.flatten(1).sum(1).float() - difference).abs().max().item()

    def test_attributions_sum_to_the_output_difference(self, model):
        assert self.completeness_error(model, n_steps=100) < 5e-3

    def test_more_steps_reduce_the_integration_error(self, model):
        assert self.completeness_error(model, n_steps=300) < self.completeness_error(
            model, n_steps=10
        )


class TestAttentionExplainers:
    """Run on an ``nn.MultiheadAttention`` model, the kind torchvision's ViT uses."""

    @pytest.fixture
    def model(self):
        torch.manual_seed(0)
        return TinyViT().eval()

    @pytest.fixture
    def images(self):
        return quadrant_images(4)

    @pytest.mark.parametrize(
        "explainer_type", [AttentionRollout, TransformerAttribution], ids=lambda e: e.__name__
    )
    def test_returns_one_map_per_image_at_input_resolution(self, explainer_type, model, images):
        targets = model(images).argmax(-1)
        attributions = explainer_type(model, discard_ratio=0.0).attribute(images, targets)

        assert attributions.shape == (4, 1, 16, 16)
        assert attributions.isfinite().all() and attributions.abs().sum() > 0

    @pytest.mark.parametrize(
        "explainer_type", [AttentionRollout, TransformerAttribution], ids=lambda e: e.__name__
    )
    def test_a_model_without_attention_is_refused(self, explainer_type, images):
        model = SmallCNN().eval()

        with pytest.raises(ValueError, match="found no attention layer"):
            explainer_type(model).attribute(images, model(images).argmax(-1))

    def test_rollout_is_positive_when_no_attention_is_discarded(self, model, images):
        targets = model(images).argmax(-1)
        attributions = AttentionRollout(model, discard_ratio=0.0).attribute(images, targets)
        assert (attributions > 0).all()

    def test_discarding_low_attention_makes_the_map_sparser(self, model, images):
        targets = model(images).argmax(-1)
        full = AttentionRollout(model, discard_ratio=0.0).attribute(images, targets)
        sparse = AttentionRollout(model, discard_ratio=0.9).attribute(images, targets)

        assert (sparse == 0).sum() > (full == 0).sum()

    def test_rollout_does_not_depend_on_the_target(self, model, images):
        explainer = AttentionRollout(model, discard_ratio=0.0)
        for_class_0 = explainer.attribute(images, torch.zeros(4, dtype=torch.long))
        for_class_1 = explainer.attribute(images, torch.ones(4, dtype=torch.long))

        assert torch.equal(for_class_0, for_class_1)

    def test_transformer_attribution_depends_on_the_target(self, model, images):
        explainer = TransformerAttribution(model, discard_ratio=0.0)
        for_class_0 = explainer.attribute(images, torch.zeros(4, dtype=torch.long))
        for_class_1 = explainer.attribute(images, torch.ones(4, dtype=torch.long))

        assert not torch.allclose(for_class_0, for_class_1)


class TestTimmVisionTransformer:
    """The attention modules of timm are converted into ``nn.MultiheadAttention``,
    which the attention explainers and LRP know how to handle.
    """

    @pytest.fixture
    def images(self):
        return quadrant_images(4)

    @staticmethod
    def make_model(**kwargs):
        timm_vit = pytest.importorskip("timm.models.vision_transformer")
        torch.manual_seed(0)
        model = timm_vit.VisionTransformer(
            img_size=16, patch_size=4, embed_dim=16, depth=2, num_heads=2, num_classes=3, **kwargs
        )
        # timm starts every bias at zero. Move them, so that a lost bias shows.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.05 * torch.randn_like(parameter))
        return model.eval()

    @pytest.mark.parametrize("qkv_bias", [True, False])
    def test_the_converted_attention_reproduces_the_model(self, images, qkv_bias):
        model = self.make_model(qkv_bias=qkv_bias)
        expected = model(images)
        composite = LayerMapComposite(layer_map=[], canonizers=default_attention_converters)

        with composite.context(model) as converted:
            attention = converted.blocks[0].attn._converted_module["_converted_self_attention"]
            outputs = converted(images)

        assert isinstance(attention, nn.MultiheadAttention)
        assert torch.allclose(outputs, expected, atol=1e-6)

    def test_the_model_is_restored_after_the_conversion(self, images):
        model = self.make_model()
        expected = model(images)

        AttentionRollout(model).attribute(images, expected.argmax(-1))

        assert not hasattr(model.blocks[0].attn, "_converted_module")
        assert torch.equal(model(images), expected)

    @pytest.mark.parametrize(
        "explainer_type",
        [AttentionRollout, TransformerAttribution, LRPUniformEpsilon],
        ids=lambda e: e.__name__,
    )
    def test_explainers_support_the_model(self, explainer_type, images):
        model = self.make_model()

        attributions = explainer_type(model).attribute(images, model(images).argmax(-1))

        assert attributions.shape[0] == 4
        assert attributions.isfinite().all() and attributions.abs().sum() > 0
