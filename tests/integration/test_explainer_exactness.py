"""Integration tests: explainers checked against values that are known exactly.

For a linear model ``f(x) = Wx + b`` the gradient of class ``t`` is the row
``W[t]``, and the contribution of each input is ``W[t] * x``. For a ReLU
network without biases, the output is homogeneous in the input, which ties
LRP with a vanishing epsilon to gradient times input. These identities turn
"it returns something" into "it returns the right thing".
"""

import copy
import warnings

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from zennit.canonizers import Canonizer
from zennit.composites import LayerMapComposite

from pnpxai.explainers import (
    AE,
    AttentionRollout,
    Gradient,
    GradientXInput,
    IntegratedGradients,
    KernelShap,
    Lime,
    LRPEpsilonAlpha2Beta1,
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
from pnpxai.explainers.rap.rap import RelativeAttributePropagation
from pnpxai.explainers.utils.baselines import (
    InvertBaselineFunction,
    MeanBaselineFunction,
    ZeroBaselineFunction,
)
from pnpxai.explainers.utils.feature_masks import FeatureMaskFunction
from tests.toy_models import (
    VOCAB_SIZE,
    DenseLayerCNN,
    OutOfOrderCNN,
    SmallCNN,
    TinyViT,
    linear_classifier,
    quadrant_images,
    random_token_ids,
    with_batch_norm_statistics,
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


class TestLRPWithBatchNorm:
    """For the time of an attribution, LRP merges each batch norm into the layer
    that feeds it. Which layer that is follows from the flow of data, not from
    the order in which the layers are registered.
    """

    LRP = [LRPUniformEpsilon, LRPEpsilonPlus, LRPEpsilonGammaBox, LRPEpsilonAlpha2Beta1]

    @staticmethod
    def same_parameters(state, other):
        return state.keys() == other.keys() and all(
            torch.equal(state[name], other[name]) for name in state
        )

    @pytest.fixture
    def images(self):
        return torch.randn(4, 3, 8, 8)

    @pytest.mark.parametrize("explainer_type", LRP)
    def test_the_order_of_registration_does_not_change_the_explanation(
        self, explainer_type, images
    ):
        model = with_batch_norm_statistics(OutOfOrderCNN())
        targets = model(images).argmax(-1)

        attributions = explainer_type(model).attribute(images, targets)

        expected = explainer_type(model.in_order()).attribute(images, targets)
        assert torch.allclose(attributions, expected, atol=1e-6)
        assert attributions.abs().sum() > 0

    @pytest.mark.parametrize("explainer_type", LRP)
    def test_a_dense_layer_is_explained_and_left_as_it_was(self, explainer_type, images):
        model = with_batch_norm_statistics(DenseLayerCNN())
        before = copy.deepcopy(model.state_dict())
        targets = model(images).argmax(-1)

        attributions = explainer_type(model).attribute(images, targets)

        assert attributions.shape == images.shape
        assert attributions.isfinite().all() and attributions.abs().sum() > 0
        assert self.same_parameters(model.state_dict(), before)

    def test_a_registration_that_fails_leaves_the_model_as_it_was(self, images):
        class Failing(Canonizer):
            def apply(self, root_module):
                raise RuntimeError("no canonization")

            def register(self):
                pass

            def remove(self):
                pass

        model = with_batch_norm_statistics(OutOfOrderCNN())
        before = copy.deepcopy(model.state_dict())
        # The canonizers of the caller are applied after the batch norms are merged.
        explainer = LRPUniformEpsilon(model, zennit_canonizers=[Failing()])

        with pytest.raises(RuntimeError, match="no canonization"):
            explainer.attribute(images, model(images).argmax(-1))

        assert self.same_parameters(model.state_dict(), before)


class TestAEOnResidualBlocks:
    """AE gives a residual block of ResNet the rule of its reference
    implementation. torchvision and timm build the same block under different
    names, and AE has to treat both alike.
    """

    @pytest.fixture
    def images(self):
        return torch.randn(2, 3, 32, 32)

    @staticmethod
    def resnets(block, **block_args):
        """A small ResNet of torchvision and the one of timm with its parameters."""
        timm_resnet = pytest.importorskip("timm.models.resnet")
        torchvision_resnet = pytest.importorskip("torchvision.models.resnet")
        reference = with_batch_norm_statistics(
            torchvision_resnet.ResNet(getattr(torchvision_resnet, block), [1, 1, 1, 1], 3)
        )
        model = timm_resnet.ResNet(
            getattr(timm_resnet, block), [1, 1, 1, 1], num_classes=3, block_args=block_args
        ).eval()
        model.load_state_dict(reference.state_dict(), strict=not block_args)
        return reference, model

    @pytest.mark.parametrize("block", ["BasicBlock", "Bottleneck"])
    def test_a_resnet_of_timm_is_explained_like_the_one_of_torchvision(self, block, images):
        reference, model = self.resnets(block)
        targets = reference(images).argmax(-1)
        assert torch.allclose(model(images), reference(images), atol=1e-6)

        attributions = AE(model).attribute(images, targets)

        assert torch.allclose(attributions, AE(reference).attribute(images, targets), atol=1e-7)
        assert attributions.abs().sum() > 0

    def test_a_block_with_more_in_its_main_path_is_traced_like_any_other_layer(self, images):
        # Squeeze and excitation multiplies the features of the main path by a
        # gate. The rule of the reference block would pass it over in silence.
        _, model = self.resnets("BasicBlock", attn_layer="se")

        with pytest.raises(NotImplementedError, match="AE has no propagation rule for node 'mul"):
            AE(model).attribute(images, model(images).argmax(-1))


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

    class WithModules(nn.Module):
        def __init__(self, activation):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.activation = activation()
            self.pool = nn.AdaptiveAvgPool2d(2)
            self.norm = nn.LayerNorm(8)
            self.fc = nn.Linear(32, 3)

        def forward(self, x):
            x = self.pool(self.activation(self.conv(x)))
            x = self.norm(x.permute(0, 2, 3, 1))
            return self.fc(x.flatten(1))

    class WithFunctions(WithModules):
        def __init__(self, activation, function):
            super().__init__(activation)
            self.function = function

        def forward(self, x):
            x = F.adaptive_avg_pool2d(self.function(self.conv(x)), 2)
            x = F.layer_norm(torch.permute(x, (0, 2, 3, 1)), (8,), self.norm.weight, self.norm.bias)
            return self.fc(x.flatten(1))

    @pytest.fixture
    def inputs(self):
        return torch.randn(5, self.ROWS, self.COLUMNS)

    @pytest.mark.parametrize(
        "activation, function",
        [(nn.ReLU6, F.relu6), (nn.SiLU, F.silu), (nn.Hardswish, F.hardswish), (nn.ELU, F.elu)],
        ids=["relu6", "silu", "hardswish", "elu"],
    )
    def test_functions_get_the_relevance_of_their_modules(self, activation, function):
        # Pooling, activation, normalization and reordering: once as modules
        # and methods, once as functions of the same parameters.
        with_modules = self.WithModules(activation).eval()
        with_functions = self.WithFunctions(activation, function).eval()
        with_functions.load_state_dict(with_modules.state_dict())
        images = torch.randn(4, 3, 8, 8)
        targets = with_modules(images).argmax(-1)
        assert torch.equal(with_functions(images), with_modules(images))

        attributions = RAP(with_functions).attribute(images, targets)

        expected = RAP(with_modules).attribute(images, targets)
        assert torch.allclose(attributions, expected, atol=1e-6)
        assert attributions.abs().sum() > 0

    def test_an_identity_changes_nothing(self):
        layers = [
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(2),
            nn.Flatten(), nn.Linear(32, 3),
        ]
        model = nn.Sequential(*layers).eval()
        with_identities = nn.Sequential(
            layers[0], nn.Identity(), *layers[1:4], nn.Identity(), layers[4]
        ).eval()
        images = torch.randn(4, 3, 8, 8)
        targets = model(images).argmax(-1)

        attributions = RAP(with_identities).attribute(images, targets)

        assert torch.equal(attributions, RAP(model).attribute(images, targets))
        assert attributions.abs().sum() > 0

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


class TestRAPOnConvolutions:
    """A convolution with groups or dilation equals a plain convolution whose
    weight is zero wherever the other has none. RAP has to give both the same
    relevance.
    """

    @staticmethod
    def plain_copy(conv):
        kernel_size = [d * (k - 1) + 1 for k, d in zip(conv.kernel_size, conv.dilation)]
        plain = type(conv)(
            conv.in_channels, conv.out_channels, kernel_size, conv.stride, conv.padding
        )
        n_in, n_out = conv.in_channels // conv.groups, conv.out_channels // conv.groups
        dilated = tuple(slice(None, None, d) for d in conv.dilation)
        with torch.no_grad():
            plain.weight.zero_()
            for group in range(conv.groups):
                outputs = slice(group * n_out, (group + 1) * n_out)
                inputs = slice(group * n_in, (group + 1) * n_in)
                plain.weight[(outputs, inputs) + dilated] = conv.weight[outputs]
            plain.bias.copy_(conv.bias)
        return plain

    def assert_same_relevance_as_with_plain_convolutions(self, model, inputs):
        model = model.eval()
        plain = nn.Sequential(
            *(self.plain_copy(m) if hasattr(m, "groups") else m for m in model)
        )
        targets = model(inputs).argmax(-1)
        assert torch.allclose(model(inputs), plain(inputs), atol=1e-5)

        attributions = RAP(model).attribute(inputs, targets)

        expected = RAP(plain).attribute(inputs, targets)
        assert torch.allclose(attributions, expected, rtol=1e-3, atol=1e-6)
        assert attributions.abs().sum() > 0

    @pytest.mark.parametrize(
        "first, second",
        [
            ({}, {"groups": 2}),
            ({}, {"groups": 8}),
            ({}, {"dilation": 2, "padding": 2}),
            ({}, {"groups": 4, "dilation": 2, "stride": 2}),
            ({"dilation": 2}, {}),
            ({"stride": 3, "padding": 2}, {}),
        ],
        ids=[
            "groups", "depthwise", "dilation", "groups, dilation and stride",
            "dilation in the first layer", "stride in the first layer",
        ],
    )
    def test_2d(self, first, second):
        # The image is not square: height and width are strided differently.
        model = nn.Sequential(
            nn.Conv2d(3, 8, 3, **{"padding": 1, **first}), nn.ReLU(),
            nn.Conv2d(8, 8, 3, **{"padding": 1, **second}), nn.ReLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(32, 3),
        )
        self.assert_same_relevance_as_with_plain_convolutions(model, torch.randn(2, 3, 12, 10))

    def test_1d(self):
        model = nn.Sequential(
            nn.Conv1d(4, 8, 3, padding=1), nn.ReLU(),
            nn.Conv1d(8, 8, 3, padding=2, dilation=2, groups=4), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(32, 2),
        )
        self.assert_same_relevance_as_with_plain_convolutions(model, torch.randn(2, 4, 20))


class TestRAPOnAttention:
    """RAP propagates relevance through ``nn.MultiheadAttention`` with the rules
    of the operations the module consists of. The reference is the same
    attention written as plain operations, for each of which RAP has a rule.
    """

    BATCH, LENGTH, MEMORY, DIM, HEADS, N_CLASSES = 3, 5, 7, 8, 2, 4

    class PlainAttention(nn.Module):
        """``nn.MultiheadAttention`` as linear layers, matrix products and a softmax."""

        def __init__(self, attention, batch):
            super().__init__()
            dim = attention.embed_dim
            self.batch, self.heads, self.head_dim = batch, attention.num_heads, attention.head_dim
            self.q, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.k, self.v = nn.Linear(attention.kdim, dim), nn.Linear(attention.vdim, dim)
            if attention._qkv_same_embed_dim:
                weights = attention.in_proj_weight.chunk(3)
            else:
                weights = (
                    attention.q_proj_weight, attention.k_proj_weight, attention.v_proj_weight
                )
            biases = attention.in_proj_bias.chunk(3)
            with torch.no_grad():
                for layer, weight, bias in zip((self.q, self.k, self.v), weights, biases):
                    layer.weight.copy_(weight)
                    layer.bias.copy_(bias)
            self.out.load_state_dict(attention.out_proj.state_dict())

        def split_heads(self, x):
            return x.view(self.batch, -1, self.heads, self.head_dim).transpose(1, 2)

        def forward(self, query, memory):
            q, k, v = (
                self.split_heads(layer(x))
                for layer, x in zip((self.q, self.k, self.v), (query, memory, memory))
            )
            scores = torch.matmul(q, k.transpose(-2, -1)) / self.head_dim**0.5
            attended = torch.matmul(scores.softmax(-1), v)
            return self.out(attended.transpose(1, 2).reshape(self.batch, -1, self.q.out_features))

    class Model(nn.Module):
        """An optional linear layer, attention, and a linear head on the mean token."""

        def __init__(self, attention, n_classes, embed):
            super().__init__()
            self.embed = nn.Linear(attention.embed_dim, attention.embed_dim) if embed else None
            self.embed_memory = nn.Linear(attention.kdim, attention.kdim)
            self.attention = attention
            self.head = nn.Linear(attention.embed_dim, n_classes)
            self.key_padding_mask = self.attn_mask = None

        def attend(self, query, memory):
            if not isinstance(self.attention, nn.MultiheadAttention):
                return self.attention(query, memory)
            if not self.attention.batch_first:
                query, memory = query.transpose(0, 1), memory.transpose(0, 1)
            attended, _ = self.attention(
                query, memory, memory,
                key_padding_mask=self.key_padding_mask, attn_mask=self.attn_mask,
            )
            return attended if self.attention.batch_first else attended.transpose(0, 1)

    class SelfAttending(Model):
        def forward(self, x):
            hidden = x if self.embed is None else self.embed(x)
            return self.head(self.attend(hidden, hidden).mean(1))

    class CrossAttending(Model):
        def forward(self, x, memory):
            hidden = x if self.embed is None else self.embed(x)
            return self.head(self.attend(hidden, self.embed_memory(memory)).mean(1))

    def build(self, model_type, memory_dim=DIM, embed=True, **options):
        attention = nn.MultiheadAttention(
            self.DIM, self.HEADS, kdim=memory_dim, vdim=memory_dim, **options
        )
        model = model_type(attention, self.N_CLASSES, embed).eval()
        # PyTorch starts the biases of the attention at zero. Move every
        # parameter, so that a lost bias or a mixed-up weight shows.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(0.3 * torch.randn_like(parameter))
        return model

    def with_plain_operations(self, model):
        plain = copy.deepcopy(model)
        plain.attention = self.PlainAttention(model.attention, self.BATCH)
        return plain

    def relevance(self, model, *inputs):
        method = RelativeAttributePropagation(model)
        outputs = method.run(*inputs)
        targets = torch.arange(len(outputs)) % self.N_CLASSES
        return method.relprop(nn.functional.one_hot(targets, self.N_CLASSES).to(outputs.dtype))

    @pytest.fixture
    def x(self):
        return torch.randn(self.BATCH, self.LENGTH, self.DIM)

    @pytest.mark.parametrize("embed", [True, False], ids=["after a layer", "as the first layer"])
    @pytest.mark.parametrize("batch_first", [True, False], ids=["batch first", "sequence first"])
    def test_self_attention_equals_its_plain_operations(self, x, batch_first, embed):
        model = self.build(self.SelfAttending, embed=embed, batch_first=batch_first)
        plain = self.with_plain_operations(model)
        assert torch.allclose(model(x), plain(x), atol=1e-5)

        relevance = self.relevance(model, x)

        assert torch.allclose(relevance, self.relevance(plain, x), atol=1e-5)
        assert relevance.abs().sum() > 0

    @pytest.mark.parametrize("memory_dim", [DIM, 6], ids=["same width", "other width"])
    @pytest.mark.parametrize("batch_first", [True, False], ids=["batch first", "sequence first"])
    def test_cross_attention_equals_its_plain_operations(self, x, batch_first, memory_dim):
        model = self.build(self.CrossAttending, memory_dim, batch_first=batch_first)
        plain = self.with_plain_operations(model)
        memory = torch.randn(self.BATCH, self.MEMORY, memory_dim)
        assert torch.allclose(model(x, memory), plain(x, memory), atol=1e-5)

        of_x, of_memory = self.relevance(model, x, memory)
        expected_of_x, expected_of_memory = self.relevance(plain, x, memory)

        assert torch.allclose(of_x, expected_of_x, atol=1e-5)
        assert torch.allclose(of_memory, expected_of_memory, atol=1e-5)
        assert of_x.abs().sum() > 0 and of_memory.abs().sum() > 0

    @pytest.mark.parametrize("mask", ["key_padding_mask", "attn_mask"])
    def test_a_masked_position_equals_a_position_that_is_left_out(self, x, mask):
        # The last two positions of the memory are masked for every query.
        model = self.build(self.CrossAttending, batch_first=True)
        masked = copy.deepcopy(model)
        n_queries = self.BATCH if mask == "key_padding_mask" else self.LENGTH
        setattr(masked, mask, torch.arange(self.MEMORY).expand(n_queries, -1) >= self.MEMORY - 2)
        memory = torch.randn(self.BATCH, self.MEMORY, self.DIM)

        of_x, of_memory = self.relevance(masked, x, memory)
        expected_of_x, expected_of_memory = self.relevance(model, x, memory[:, :-2])

        assert torch.allclose(of_x, expected_of_x, atol=1e-6)
        assert torch.allclose(of_memory[:, :-2], expected_of_memory, atol=1e-6)
        assert (of_memory[:, -2:] == 0).all()

    @pytest.mark.parametrize(
        "options",
        [{"bias": False}, {"add_bias_kv": True}, {"add_zero_attn": True}],
        ids=lambda options: next(iter(options)),
    )
    def test_the_options_of_the_module_are_supported(self, x, options):
        model = self.build(self.CrossAttending, batch_first=True, **options)
        memory = torch.randn(self.BATCH, self.MEMORY, self.DIM)

        of_x, of_memory = self.relevance(model, x, memory)

        assert of_x.shape == x.shape and of_memory.shape == memory.shape
        assert of_x.isfinite().all() and of_memory.isfinite().all()
        assert of_x.abs().sum() > 0 and of_memory.abs().sum() > 0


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
