"""Unit tests for ``pnpxai.utils`` and ``pnpxai.messages``."""

import random

import numpy as np
import pytest
import torch

from pnpxai import utils
from pnpxai.messages import get_message


class TestTupleFormatting:
    @pytest.mark.parametrize(
        "obj, expected",
        [
            ([1, 2], (1, 2)),
            ((1, 2), (1, 2)),
            (None, ()),
            (3, (3,)),
            ("ab", ("ab",)),
        ],
    )
    def test_format_into_tuple(self, obj, expected):
        assert utils.format_into_tuple(obj) == expected

    def test_a_tensor_is_one_item_not_a_sequence(self):
        tensor = torch.zeros(2, 3)
        formatted = utils.format_into_tuple(tensor)
        assert len(formatted) == 1 and formatted[0] is tensor

    def test_format_out_tuple_if_single(self):
        pair = (1, 2)
        assert utils.format_out_tuple_if_single((7,)) == 7
        assert utils.format_out_tuple_if_single(pair) is pair
        assert utils.format_out_tuple_if_single(()) == ()

    def test_single_item_round_trip(self):
        tensor = torch.ones(2)
        assert utils.format_out_tuple_if_single(utils.format_into_tuple(tensor)) is tensor

    def test_format_into_tuple_all(self):
        assert utils.format_into_tuple_all(a=1, b=[1, 2], c=None) == {
            "a": (1,),
            "b": (1, 2),
            "c": (),
        }


class TestParamKey:
    def test_joins_parts_with_dots(self):
        assert utils.generate_param_key("explainer", "baseline_fn", "method") == (
            "explainer.baseline_fn.method"
        )

    def test_skips_none_parts(self):
        assert utils.generate_param_key("explainer", None, "n_steps") == "explainer.n_steps"
        assert utils.generate_param_key(None, None) == ""

    def test_non_string_parts_are_converted(self):
        assert utils.generate_param_key("layer", 3) == "layer.3"


class TestRecursiveMapping:
    def test_maps_tensors_and_keeps_the_structure(self):
        data = {"a": [torch.ones(2), (torch.zeros(1), "text")], "b": 3}
        mapped = utils.map_recursive(data, lambda tensor: tensor + 1)

        assert isinstance(mapped["a"], list) and isinstance(mapped["a"][1], tuple)
        assert torch.equal(mapped["a"][0], torch.full((2,), 2.0))
        assert torch.equal(mapped["a"][1][0], torch.ones(1))
        assert mapped["a"][1][1] == "text" and mapped["b"] == 3

    def test_does_not_change_the_input(self):
        tensor = torch.ones(2)
        utils.map_recursive([tensor], lambda value: value * 5)
        assert torch.equal(tensor, torch.ones(2))

    def test_to_device_keeps_values_and_structure(self):
        data = (torch.arange(3), {"k": torch.ones(2)})
        moved = utils.to_device(data, torch.device("cpu"))

        assert isinstance(moved, tuple) and set(moved[1]) == {"k"}
        assert torch.equal(moved[0], data[0]) and moved[0].device.type == "cpu"


class TestFlatten:
    def test_flattens_nested_sequences(self):
        assert utils.flatten([1, (2, [3, 4]), 5]) == [1, 2, 3, 4, 5]

    def test_flattens_dictionary_values(self):
        assert utils.flatten({"a": 1, "b": [2, 3]}) == [1, 2, 3]

    def test_wraps_a_scalar(self):
        assert utils.flatten(7) == [7]


class TestSetSeed:
    @pytest.fixture(autouse=True)
    def restore_cudnn_flags(self):
        # set_seed also switches cuDNN to deterministic mode for the process.
        flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
        yield
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags

    def test_switches_cudnn_to_deterministic_mode(self):
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = False, True
        utils.set_seed(0)
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark

    def test_makes_all_three_generators_reproducible(self):
        def draw():
            return random.random(), np.random.rand(), torch.rand(3)

        utils.set_seed(11)
        first = draw()
        utils.set_seed(11)
        second = draw()

        assert first[0] == second[0] and first[1] == second[1]
        assert torch.equal(first[2], second[2])

    def test_different_seeds_differ(self):
        utils.set_seed(1)
        first = torch.rand(3)
        utils.set_seed(2)
        assert not torch.equal(first, torch.rand(3))

    def test_accepts_values_that_convert_to_int(self):
        utils.set_seed("5")
        first = torch.rand(2)
        utils.set_seed(5.0)
        assert torch.equal(first, torch.rand(2))


class TestSmallHelpers:
    def test_class_to_string(self):
        assert utils.class_to_string(torch.nn.ReLU()) == "ReLU"

    def test_custom_iterator_maps_and_can_be_restarted(self):
        iterator = utils.CustomIterator([1, 2, 3], lambda value: value * 2)
        assert list(iterator) == [2, 4, 6]
        assert list(iterator) == [2, 4, 6]

    def test_singleton_returns_one_instance(self):
        class Registry(metaclass=utils.Singleton):
            def __init__(self, value):
                self.value = value

        first, second = Registry(1), Registry(2)
        assert first is second and second.value == 1

    def test_observable_calls_subscribers_in_order(self):
        observable, seen = utils.Observable(), []
        observable.subscribe(lambda event: seen.append(("first", event)))
        observable.subscribe(lambda event: seen.append(("second", event)))

        observable.fire("done")

        assert seen == [("first", "done"), ("second", "done")]

    def test_open_file_or_name_opens_and_closes_a_path(self, tmp_path):
        path = tmp_path / "note.txt"
        with utils.open_file_or_name(str(path), "w") as handle:
            handle.write("hello")
        assert handle.closed and path.read_text() == "hello"

    def test_open_file_or_name_leaves_an_open_file_open(self, tmp_path):
        with open(tmp_path / "note.txt", "w") as handle:
            with utils.open_file_or_name(handle) as same:
                assert same is handle
            assert not handle.closed


class TestLinearFromParams:
    def test_layer_reproduces_the_affine_map(self):
        weight, bias = torch.randn(2, 3), torch.randn(2)
        layer = utils.linear_from_params(weight, bias)

        inputs = torch.randn(4, 3)
        assert torch.allclose(layer(inputs), inputs @ weight.T + bias)
        assert (layer.in_features, layer.out_features) == (3, 2)

    @pytest.mark.xfail(
        strict=True,
        raises=AttributeError,
        reason="Known defect: linear_from_params assigns the bias even when none is given.",
    )
    def test_bias_is_optional(self):
        weight = torch.randn(2, 3)
        layer = utils.linear_from_params(weight)

        inputs = torch.randn(4, 3)
        assert layer.bias is None
        assert torch.allclose(layer(inputs), inputs @ weight.T)


class TestMessages:
    def test_formats_a_known_message(self):
        assert get_message("experiment.event.explainer", explainer="Lime") == (
            "Explaining with Lime."
        )

    def test_returns_an_unknown_key_unchanged(self):
        assert get_message("no.such.key", anything=1) == "no.such.key"
