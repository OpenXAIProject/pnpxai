"""Unit tests for ``FunctionSelector``."""

import pytest

from pnpxai.explainers.utils.function_selectors import FunctionSelector


class _Scaler:
    def __init__(self, factor=1, offset=0):
        self.factor = factor
        self.offset = offset


class _Other:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class TestFunctionSelector:
    def test_starts_empty(self):
        selector = FunctionSelector()
        assert selector.choices == [] and selector.all() == []

    def test_lists_choices_in_insertion_order(self):
        selector = FunctionSelector({"scaler": _Scaler})
        assert selector.add("other", _Other) is _Other
        assert selector.choices == ["scaler", "other"]
        assert selector.all() == [_Scaler, _Other]

    def test_get_returns_the_registered_function(self):
        selector = FunctionSelector({"scaler": _Scaler})
        assert selector.get("scaler") is _Scaler
        with pytest.raises(KeyError):
            selector.get("missing")

    def test_delete_removes_and_returns_the_function(self):
        selector = FunctionSelector({"scaler": _Scaler, "other": _Other})
        assert selector.delete("scaler") is _Scaler
        assert selector.choices == ["other"]
        assert selector.delete("scaler") is None

    def test_select_builds_an_instance_with_default_arguments(self):
        selector = FunctionSelector({"scaler": _Scaler}, default_kwargs={"factor": 3})
        selected = selector.select("scaler")
        assert isinstance(selected, _Scaler)
        assert (selected.factor, selected.offset) == (3, 0)

    def test_call_arguments_override_the_defaults(self):
        selector = FunctionSelector({"scaler": _Scaler}, default_kwargs={"factor": 3})
        selected = selector.select("scaler", factor=5, offset=1)
        assert (selected.factor, selected.offset) == (5, 1)

    def test_select_builds_a_new_instance_each_time(self):
        selector = FunctionSelector({"scaler": _Scaler})
        assert selector.select("scaler") is not selector.select("scaler")

    def test_tunables_offer_the_choices_as_a_categorical(self):
        selector = FunctionSelector({"scaler": _Scaler, "other": _Other})
        assert selector.get_tunables() == {"method": (list, {"choices": ["scaler", "other"]})}

    def test_selectors_do_not_share_registered_functions(self):
        first, second = FunctionSelector(), FunctionSelector()
        first.add("scaler", _Scaler)
        assert second.choices == []

    def test_a_selector_does_not_change_the_dictionaries_it_was_built_from(self):
        registry, defaults = {"scaler": _Scaler}, {"factor": 3}
        selector = FunctionSelector(registry, default_kwargs=defaults)

        selector.add("other", _Other)
        selector.delete("scaler")

        assert registry == {"scaler": _Scaler} and defaults == {"factor": 3}
