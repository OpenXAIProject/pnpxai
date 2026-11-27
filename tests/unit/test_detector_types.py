"""Unit tests for architecture detection and graph tracing.

They use plain ``torch.nn`` modules only, so they do not depend on the
versions of ``transformers`` or ``timm`` that happen to be installed.
"""

import pytest
import torch
from torch import fx, nn

from pnpxai.core.detector import (
    detect_model_architecture,
    extract_graph_data,
    symbolic_trace,
    types,
)
from tests.toy_models import SmallCNN, TinyTextNet, TinyViT


class TestModuleTypes:
    @pytest.mark.parametrize(
        "module, expected",
        [
            (nn.Linear(2, 2), {types.Linear}),
            (nn.Conv1d(1, 1, 1), {types.Convolution}),
            (nn.Conv2d(1, 1, 1), {types.Convolution}),
            (nn.Conv3d(1, 1, 1), {types.Convolution}),
            (nn.ConvTranspose2d(1, 1, 1), {types.Convolution}),
            (nn.LSTM(2, 2), {types.LSTM}),
            (nn.RNN(2, 2), {types.RNN}),
            # Multi-head attention holds a linear output projection.
            (nn.MultiheadAttention(4, 2), {types.Attention, types.Linear}),
            (nn.Embedding(3, 2), {types.Embedding}),
            (nn.EmbeddingBag(3, 2), {types.Embedding}),
        ],
        ids=lambda value: type(value).__name__ if isinstance(value, nn.Module) else "type",
    )
    def test_detects_a_single_module(self, module, expected):
        assert detect_model_architecture(module) == expected

    @pytest.mark.parametrize(
        "module",
        [nn.ReLU(), nn.GRU(2, 2), nn.BatchNorm2d(2), nn.MaxPool2d(2), nn.Flatten()],
        ids=lambda module: type(module).__name__,
    )
    def test_ignores_modules_outside_the_default_types(self, module):
        assert detect_model_architecture(module) == set()

    def test_type_classes_recognise_torch_modules(self):
        assert issubclass(nn.Conv2d, types.Convolution)
        assert isinstance(nn.Linear(1, 1), types.Linear)
        assert isinstance(nn.MaxPool2d(2), types.Pool)
        assert isinstance(nn.AdaptiveAvgPool2d(1), types.Pool)
        assert isinstance(nn.ReLU(), types.Activation)
        assert isinstance(nn.BatchNorm2d(2), types.BatchNorm)
        assert not isinstance(nn.Linear(1, 1), types.Convolution)


class TestDetectModelArchitecture:
    @pytest.mark.parametrize(
        "model, expected",
        [
            (SmallCNN(), {types.Convolution, types.Linear}),
            (TinyViT(), {types.Attention, types.Convolution, types.Linear}),
            (TinyTextNet(), {types.Embedding, types.Linear}),
        ],
        ids=["cnn", "vit", "text"],
    )
    def test_collects_the_types_of_nested_modules(self, model, expected):
        assert detect_model_architecture(model) == expected

    def test_looks_inside_containers(self):
        model = nn.Sequential(nn.Sequential(nn.Conv2d(1, 1, 1)), nn.ModuleList([nn.LSTM(2, 2)]))
        assert detect_model_architecture(model) == {types.Convolution, types.LSTM}

    def test_custom_targets_replace_the_defaults(self):
        detected = detect_model_architecture(SmallCNN(), targets=(types.Pool, types.Activation))
        assert detected == {types.Pool, types.Activation}

    def test_does_not_change_the_model(self):
        model = SmallCNN().train()
        before = {name: value.clone() for name, value in model.state_dict().items()}

        detect_model_architecture(model)

        assert model.training
        assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


class TestSymbolicTrace:
    def test_traced_model_computes_the_same_outputs(self):
        model = SmallCNN().eval()
        inputs = torch.randn(2, 3, 16, 16)

        traced = symbolic_trace(model)

        assert isinstance(traced, fx.GraphModule)
        assert type(traced).__name__ == "SmallCNN"
        assert torch.equal(traced(inputs), model(inputs))

    def test_torch_modules_are_kept_as_single_nodes(self):
        traced = symbolic_trace(SmallCNN())
        module_nodes = [node.target for node in traced.graph.nodes if node.op == "call_module"]
        assert module_nodes == [
            "conv1", "relu1", "pool1", "conv2", "relu2", "pool2", "flatten", "fc",
        ]

    def test_sequential_containers_are_traced_into(self):
        model = nn.Sequential(nn.Sequential(nn.Linear(2, 2), nn.ReLU()), nn.Linear(2, 1))
        traced = symbolic_trace(model)
        module_nodes = [node.target for node in traced.graph.nodes if node.op == "call_module"]
        assert module_nodes == ["0.0", "0.1", "1"]


class TestExtractGraphData:
    @pytest.fixture
    def graph_data(self):
        return extract_graph_data(symbolic_trace(SmallCNN()))

    def test_lists_every_node_with_its_operation(self, graph_data):
        nodes = graph_data["nodes"]
        assert all(set(node) == {"name", "op", "target"} for node in nodes)
        assert [node["op"] for node in nodes] == ["placeholder"] + ["call_module"] * 8 + ["output"]
        assert nodes[1]["name"] == "conv1" and nodes[1]["target"].startswith("Conv2d(3, 4")

    def test_edges_connect_existing_nodes_in_order(self, graph_data):
        names = [node["name"] for node in graph_data["nodes"]]
        edges = [(edge["source"], edge["target"]) for edge in graph_data["edges"]]

        # A plain chain: each node feeds the next one.
        assert edges == list(zip(names[:-1], names[1:]))
