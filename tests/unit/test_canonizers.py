"""Unit tests for the canonizer that merges batch norms into the layers that
feed them. A merge must not change what the model computes, and removing it
must give back the parameters the model had.
"""

import copy

import pytest
import torch
from torch import nn

from pnpxai.explainers.zennit.canonizers import DataFlowMergeBatchNorm
from tests.toy_models import DenseLayerCNN, OutOfOrderCNN, with_batch_norm_statistics


class WithSkip(nn.Module):
    """What ``conv`` gives is normalized and also added back unnormalized."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        return (self.relu(self.norm(x)) + x).mean((2, 3))


class SharedConvolution(nn.Module):
    """One convolution is applied twice, and normalized after the second time."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(4, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4)

    def forward(self, x):
        return self.norm(self.conv(self.conv(x))).mean((2, 3))


class Untraceable(nn.Module):
    """The forward pass depends on the values of the input, which symbolic
    tracing cannot follow. The layers are registered in the order of their use.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.norm = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()
        self.widen = nn.Conv2d(4, 4, 1)
        self.wide_norm = nn.BatchNorm2d(8)

    def forward(self, x):
        if x.sum() > 0:
            x = x.flip(-1)
        x = self.relu(self.norm(self.conv(x)))
        return self.wide_norm(torch.cat([x, self.widen(x)], 1)).mean((2, 3))


def merged_pairs(model, instances):
    names = {module: name for name, module in model.named_modules()}
    return [
        (names[instance.linears[0]], names[instance.batch_norm]) for instance in instances
    ]


def same_parameters(state, other):
    return state.keys() == other.keys() and all(
        torch.equal(state[name], other[name]) for name in state
    )


@pytest.fixture
def images():
    return torch.randn(2, 3, 8, 8)


class TestDataFlowMergeBatchNorm:
    @pytest.mark.parametrize(
        "model_type, expected",
        [
            (DenseLayerCNN, [("stem", "norm0"), ("conv1", "norm2")]),
            (OutOfOrderCNN, [("first", "norm")]),
            (WithSkip, []),
            (Untraceable, [("conv", "norm")]),
        ],
        ids=["dense layer", "registered out of order", "second user", "untraceable"],
    )
    def test_a_batch_norm_is_merged_into_the_layer_that_feeds_only_it(
        self, model_type, expected, images
    ):
        model = with_batch_norm_statistics(model_type())
        outputs = model(images)

        instances = DataFlowMergeBatchNorm().apply(model)

        assert merged_pairs(model, instances) == expected
        # The merged model computes the same function.
        assert torch.allclose(model(images), outputs, atol=1e-5)

    def test_a_layer_that_is_used_twice_is_not_merged(self):
        model = with_batch_norm_statistics(SharedConvolution())

        assert DataFlowMergeBatchNorm().apply(model) == []

    @pytest.mark.parametrize("model_type", [DenseLayerCNN, OutOfOrderCNN, Untraceable])
    def test_removing_the_merges_restores_the_parameters(self, model_type):
        model = with_batch_norm_statistics(model_type())
        before = copy.deepcopy(model.state_dict())

        instances = DataFlowMergeBatchNorm().apply(model)
        merged = copy.deepcopy(model.state_dict())
        for instance in instances:
            instance.remove()

        assert not same_parameters(merged, before)
        assert same_parameters(model.state_dict(), before)

    def test_a_merge_that_fails_undoes_the_merges_before_it(self):
        class FailingAtTheSecondMerge(DataFlowMergeBatchNorm):
            n_merged = 0

            @staticmethod
            def merge_batch_norm(modules, batch_norm):
                if FailingAtTheSecondMerge.n_merged == 1:
                    # as zennit does before it multiplies the parameters
                    modules[0].bias = nn.Parameter(torch.zeros(1))
                    raise RuntimeError("no merge")
                FailingAtTheSecondMerge.n_merged += 1
                DataFlowMergeBatchNorm.merge_batch_norm(modules, batch_norm)

        model = with_batch_norm_statistics(DenseLayerCNN())
        before = copy.deepcopy(model.state_dict())

        with pytest.raises(RuntimeError, match="no merge"):
            FailingAtTheSecondMerge().apply(model)

        assert same_parameters(model.state_dict(), before)
