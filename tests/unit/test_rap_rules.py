"""Unit tests for the propagation rules of RAP that only move or share
relevance: reshaping operations and the mean.
"""

import pytest
import torch
from torch import nn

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
