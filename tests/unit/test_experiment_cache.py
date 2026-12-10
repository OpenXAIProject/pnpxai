"""Unit tests for ``ExperimentCache``."""

import pytest
import torch

from pnpxai.core.experiment.cache import ExperimentCache


@pytest.fixture
def cache():
    return ExperimentCache()


class TestExperimentCache:
    def test_starts_empty(self, cache):
        assert cache.get_output(0) is None
        assert cache.get_explanation(0, 0) is None
        assert cache.get_evaluation(0, 0, 0, 0) is None

    def test_round_trips_each_kind_of_result(self, cache):
        output, explanation, evaluation = torch.tensor([1.0]), torch.ones(2, 2), torch.tensor(0.5)

        cache.set_output(3, output)
        cache.set_explanation(3, 1, explanation)
        cache.set_evaluation(3, 1, 2, 0, evaluation)

        assert torch.equal(cache.get_output(3), output)
        assert torch.equal(cache.get_explanation(3, 1), explanation)
        assert torch.equal(cache.get_evaluation(3, 1, 2, 0), evaluation)

    def test_results_of_one_sample_do_not_overwrite_each_other(self, cache):
        cache.set_output(0, torch.tensor(1.0))
        cache.set_explanation(0, 0, torch.tensor(2.0))
        cache.set_evaluation(0, 0, 0, 0, torch.tensor(3.0))

        assert cache.get_output(0).item() == 1.0
        assert cache.get_explanation(0, 0).item() == 2.0
        assert cache.get_evaluation(0, 0, 0, 0).item() == 3.0

    @pytest.mark.parametrize(
        "first, second",
        [
            ((0, 0, 1, 0), (0, 0, 0, 1)),  # postprocessor and metric ids swapped
            ((0, 1, 0, 0), (1, 0, 0, 0)),  # sample and explainer ids swapped
            ((1, 0, 0, 0), (10, 0, 0, 0)),  # ids that share a prefix
            ((0, 1, 0, 0), (0, 11, 0, 0)),
        ],
    )
    def test_evaluations_are_kept_apart_by_every_id(self, cache, first, second):
        cache.set_evaluation(*first, torch.tensor(1.0))
        cache.set_evaluation(*second, torch.tensor(2.0))

        assert cache.get_evaluation(*first).item() == 1.0
        assert cache.get_evaluation(*second).item() == 2.0

    def test_explanations_are_kept_apart_by_sample_and_explainer(self, cache):
        cache.set_explanation(0, 1, torch.tensor(1.0))
        cache.set_explanation(1, 0, torch.tensor(2.0))

        assert cache.get_explanation(0, 1).item() == 1.0
        assert cache.get_explanation(1, 0).item() == 2.0
        assert cache.get_explanation(1, 1) is None

    def test_a_new_value_replaces_the_old_one(self, cache):
        cache.set_output(0, torch.tensor(1.0))
        cache.set_output(0, torch.tensor(5.0))
        assert cache.get_output(0).item() == 5.0

    def test_keeps_the_structure_of_nested_results(self, cache):
        cache.set_explanation(0, 0, (torch.ones(2), torch.zeros(3)))
        stored = cache.get_explanation(0, 0)

        assert isinstance(stored, tuple) and len(stored) == 2
        assert torch.equal(stored[0], torch.ones(2)) and torch.equal(stored[1], torch.zeros(3))

    @pytest.mark.parametrize("device", [None, "cpu", torch.device("cpu")])
    def test_stores_results_on_the_cache_device(self, device):
        cache = ExperimentCache(device)
        cache.set_output(0, torch.ones(2))
        assert cache.get_output(0).device == torch.device("cpu")
