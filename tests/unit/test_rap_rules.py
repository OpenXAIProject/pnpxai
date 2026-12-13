"""Unit tests for the propagation rules of RAP that only move or share
relevance: reshaping operations, the mean and the activations.
"""

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from pnpxai.explainers.rap import rules
from pnpxai.explainers.rap.rule_map import SUPPORTED_OPS


@pytest.fixture
def relevance():
    return torch.arange(24.0).view(2, 4, 3)


class TestTranspose:
    @pytest.mark.parametrize(
        "args, kwargs",
        [((1, 2), {}), ((1,), {"dim1": 2}), ((), {"dim0": 1, "dim1": 2})],
        ids=["positional", "mixed", "keywords"],
    )
    def test_relevance_is_transposed_back(self, relevance, args, kwargs):
        inputs = torch.zeros(2, 3, 4)
        outputs = inputs.transpose(*args, **kwargs)

        propagated = rules.Transpose().relprop(relevance, inputs, outputs, (inputs, *args), kwargs)

        assert torch.equal(propagated, relevance.transpose(1, 2))

    @pytest.mark.parametrize(
        "kind, operation",
        [("call_function", torch.transpose), ("call_method", "transpose")],
        ids=["function", "method"],
    )
    def test_is_the_rule_of_both_ways_to_transpose(self, kind, operation):
        assert SUPPORTED_OPS[kind][operation] is rules.Transpose


class TestFlatten:
    def test_relevance_gets_the_shape_of_the_input(self, relevance):
        inputs = torch.zeros(2, 4, 3)

        propagated = rules.Flatten().relprop(relevance.flatten(1), inputs, inputs.flatten(1))

        assert torch.equal(propagated, relevance)

    @pytest.mark.parametrize(
        "kind, operation",
        [("call_function", torch.flatten), ("call_method", "flatten"), ("call_module", nn.Flatten)],
        ids=["function", "method", "module"],
    )
    def test_is_the_rule_of_every_way_to_flatten(self, kind, operation):
        assert SUPPORTED_OPS[kind][operation] is rules.Flatten


class TestMean:
    def test_relevance_is_shared_in_proportion_to_the_inputs(self):
        inputs = torch.tensor([[1.0, 3.0], [2.0, 2.0]], requires_grad=True)
        relevance = torch.tensor([4.0, 8.0])

        propagated = rules.Mean().relprop(relevance, inputs, inputs.mean(1), (inputs, 1), {})

        assert torch.allclose(propagated, torch.tensor([[1.0, 3.0], [4.0, 4.0]]))

    def test_relevance_is_conserved(self):
        inputs = torch.rand(3, 5, 4, requires_grad=True) + 0.1
        relevance = torch.rand(3, 4)

        propagated = rules.Mean().relprop(relevance, inputs, inputs.mean(1), (inputs, 1), {})

        assert torch.allclose(propagated.sum(1), relevance, atol=1e-6)

    @pytest.mark.parametrize(
        "kind, operation",
        [("call_function", torch.mean), ("call_method", "mean")],
        ids=["function", "method"],
    )
    def test_is_the_rule_of_both_ways_to_average(self, kind, operation):
        assert SUPPORTED_OPS[kind][operation] is rules.Mean


class TestPermute:
    @pytest.mark.parametrize(
        "args, kwargs",
        [(((2, 0, 1),), {}), ((2, 0, 1), {}), ((), {"dims": (2, 0, 1)})],
        ids=["one sequence", "separate numbers", "keyword"],
    )
    def test_relevance_is_permuted_back(self, relevance, args, kwargs):
        inputs = torch.zeros(4, 3, 2)
        outputs = inputs.permute(2, 0, 1)

        propagated = rules.Permute().relprop(relevance, inputs, outputs, (inputs, *args), kwargs)

        assert torch.equal(propagated, relevance.permute(1, 2, 0))

    @pytest.mark.parametrize(
        "kind, operation",
        [("call_function", torch.permute), ("call_method", "permute")],
        ids=["function", "method"],
    )
    def test_is_the_rule_of_both_ways_to_permute(self, kind, operation):
        assert SUPPORTED_OPS[kind][operation] is rules.Permute


class TestActivations:
    """RAP passes relevance through an activation unchanged."""

    @pytest.mark.parametrize(
        "module",
        [nn.ReLU, nn.GELU, nn.LeakyReLU, nn.ReLU6, nn.SiLU, nn.Hardswish, nn.ELU, nn.Identity],
        ids=lambda module: module.__name__,
    )
    def test_relevance_passes_unchanged(self, module, relevance):
        inputs = torch.randn(2, 4, 3)
        rule = SUPPORTED_OPS["call_module"][module](module())

        assert torch.equal(rule.relprop(relevance, inputs, module()(inputs)), relevance)


class TestFunctionsAndModules:
    @pytest.mark.parametrize(
        "function, module",
        [
            (F.relu, nn.ReLU),
            (F.gelu, nn.GELU),
            (F.leaky_relu, nn.LeakyReLU),
            (F.relu6, nn.ReLU6),
            (F.silu, nn.SiLU),
            (F.hardswish, nn.Hardswish),
            (F.elu, nn.ELU),
            (F.avg_pool2d, nn.AvgPool2d),
            (F.avg_pool1d, nn.AvgPool1d),
            (F.adaptive_avg_pool2d, nn.AdaptiveAvgPool2d),
            (F.adaptive_avg_pool1d, nn.AdaptiveAvgPool1d),
            (F.max_pool2d, nn.MaxPool2d),
            (F.max_pool1d, nn.MaxPool1d),
            (F.layer_norm, nn.LayerNorm),
        ],
        ids=lambda operation: operation.__name__,
    )
    def test_a_function_has_the_rule_of_its_module(self, function, module):
        operations = SUPPORTED_OPS
        assert operations["call_function"][function] is operations["call_module"][module]
