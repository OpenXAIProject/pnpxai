from collections import Counter
from typing import Iterator, List, Tuple

from torch import fx
from torch.nn import Module
from zennit.canonizers import MergeBatchNorm
from zennit.core import collect_leaves


class _LeafTracer(fx.Tracer):
    """Trace a model down to the layers that zennit takes for its leaves."""

    def __init__(self, leaf_types: Tuple[type, ...]) -> None:
        super().__init__()
        self.leaf_types = leaf_types

    def is_leaf_module(self, module: Module, module_qualified_name: str) -> bool:
        if isinstance(module, self.leaf_types) and not any(module.children()):
            return True
        return super().is_leaf_module(module, module_qualified_name)


class DataFlowMergeBatchNorm(MergeBatchNorm):
    """Canonizer to merge each batch norm into the linear layer whose output it
    normalizes.

    ``SequentialMergeBatchNorm`` of zennit takes a linear layer and a batch norm
    for such a pair when one is registered right after the other. In a model
    like DenseNet the batch norm registered after a convolution normalizes other
    features, and merging the two changes what the model computes or fails.

    Here the pairs are read from the traced graph of the model: a batch norm is
    merged into a linear layer only if it is the one user of what the layer
    gives. A model that cannot be traced is searched by the order of
    registration, as zennit does. In both cases a pair is left alone when the
    width of the batch norm is not the width of the layer.

    If a merge fails, the merges made before it are undone.
    """

    def apply(self, root_module: Module) -> List[MergeBatchNorm]:
        instances = []
        try:
            for linear, batch_norm in self._pairs(root_module):
                instance = self.copy()
                instances.append(instance)
                instance.register((linear,), batch_norm)
        except Exception:
            for instance in reversed(instances):
                instance.remove()
            raise
        return instances

    def _pairs(self, root_module: Module) -> List[Tuple[Module, Module]]:
        if not any(isinstance(m, self.batch_norm_type) for m in root_module.modules()):
            return []
        try:
            graph = _LeafTracer(self.linear_type + self.batch_norm_type).trace(root_module)
        except Exception:
            pairs = self._pairs_by_registration(root_module)
        else:
            pairs = self._pairs_by_data_flow(root_module, graph)
        return [
            (linear, batch_norm) for linear, batch_norm in pairs
            if _width(linear) == batch_norm.num_features
        ]

    def _pairs_by_data_flow(
        self, root_module: Module, graph: fx.Graph
    ) -> Iterator[Tuple[Module, Module]]:
        nodes = [node for node in graph.nodes if node.op == "call_module"]
        n_calls = Counter(node.target for node in nodes)
        for node in nodes:
            source = node.args[0] if node.args else node.kwargs.get("input")
            if not isinstance(source, fx.Node) or source.op != "call_module":
                continue
            linear = root_module.get_submodule(source.target)
            batch_norm = root_module.get_submodule(node.target)
            if (
                isinstance(linear, self.linear_type)
                and isinstance(batch_norm, self.batch_norm_type)
                # merged parameters hold for this one connection only
                and len(source.users) == 1
                and n_calls[source.target] == n_calls[node.target] == 1
            ):
                yield linear, batch_norm

    def _pairs_by_registration(self, root_module: Module) -> Iterator[Tuple[Module, Module]]:
        last_leaf = None
        for leaf in collect_leaves(root_module):
            if isinstance(last_leaf, self.linear_type) and isinstance(leaf, self.batch_norm_type):
                yield last_leaf, leaf
            last_leaf = leaf


def _width(linear: Module) -> int:
    """Number of features or channels that a linear layer or a convolution gives."""
    return getattr(linear, "out_channels", getattr(linear, "out_features", None))
