"""Unit tests for ``ExperimentManager``: ids, data access and cached results.

The manager only stores what it is given, so plain objects stand in for the
explainers, post-processors and metrics.
"""

import pytest
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from pnpxai.core.experiment.manager import ExperimentManager

N_SAMPLES = 6


@pytest.fixture
def inputs():
    return torch.arange(2.0 * N_SAMPLES).view(N_SAMPLES, 2)


@pytest.fixture
def labels():
    return torch.arange(N_SAMPLES)


@pytest.fixture
def loader(inputs, labels):
    return DataLoader(TensorDataset(inputs, labels), batch_size=4)


@pytest.fixture
def manager(loader):
    return ExperimentManager(loader)


class TestComponents:
    def test_ids_are_assigned_in_order(self, manager):
        first, second = object(), object()

        assert manager.add_explainer(first) == 0
        assert manager.add_explainer(second) == 1
        assert manager.get_explainer_by_id(1) is second
        assert manager.get_explainers() == ([first, second], [0, 1])
        assert manager.all_explainers == [first, second]

    def test_each_kind_of_component_has_its_own_ids(self, manager):
        explainer, postprocessor, metric = object(), object(), object()

        assert manager.add_explainer(explainer) == 0
        assert manager.add_postprocessor(postprocessor) == 0
        assert manager.add_metric(metric) == 0

        assert manager.get_postprocessor_by_id(0) is postprocessor
        assert manager.get_metric_by_id(0) is metric
        assert manager.get_postprocessors() == ([postprocessor], [0])
        assert manager.get_metrics() == ([metric], [0])
        assert manager.has_metrics

    def test_a_subset_can_be_requested_by_id(self, manager):
        components = [object() for _ in range(3)]
        for component in components:
            manager.add_explainer(component)

        assert manager.get_explainers([2, 0]) == ([components[2], components[0]], [2, 0])
        assert manager.batch_explainers_by_ids([1]) == [components[1]]

    def test_clear_forgets_explainers_metrics_and_results(self, manager):
        manager.add_explainer(object())
        manager.add_metric(object())
        manager.cache_outputs([0], torch.ones(1, 3))

        manager.clear()

        assert manager.explainers == [] and manager.metrics == []
        assert manager.get_output_by_id(0) is None and not manager.has_metrics


class TestData:
    def test_every_sample_is_selected_by_default(self, manager):
        assert manager.get_data_ids() == list(range(N_SAMPLES))
        assert manager.is_batched

    def test_data_ids_can_be_narrowed_and_reset(self, manager):
        manager.set_data_ids([1, 3])
        assert manager.get_data_ids() == [1, 3]

        manager.set_data_ids()
        assert manager.get_data_ids() == list(range(N_SAMPLES))

    def test_batch_data_by_ids_collates_the_requested_samples(self, manager, inputs, labels):
        batch_inputs, batch_labels = manager.batch_data_by_ids([4, 0])

        assert torch.equal(batch_inputs, inputs[[4, 0]])
        assert torch.equal(batch_labels, labels[[4, 0]])

    def test_get_data_by_id_returns_one_unbatched_sample(self, manager, inputs, labels):
        sample_input, sample_label = manager.get_data_by_id(2)

        assert torch.equal(sample_input, inputs[2])
        assert sample_label.item() == labels[2].item()

    def test_get_data_returns_a_loader_over_the_subset(self, manager, inputs):
        subset_loader, data_ids = manager.get_data([5, 1, 2])

        assert data_ids == [5, 1, 2]
        assert isinstance(subset_loader, DataLoader) and subset_loader.batch_size == 4
        (batch,) = list(subset_loader)
        assert torch.equal(batch[0], inputs[[5, 1, 2]])

    def test_get_data_defaults_to_the_selected_ids(self, manager):
        manager.set_data_ids([0, 1])
        _, data_ids = manager.get_data()
        assert data_ids == [0, 1]

    def test_get_all_data_returns_the_original_loader(self, manager, loader):
        assert manager.get_all_data() is loader

    def test_an_unbatched_loader_is_reported_as_such(self, inputs, labels):
        manager = ExperimentManager(DataLoader(TensorDataset(inputs, labels), batch_size=None))
        assert not manager.is_batched


class TestOtherDataSources:
    """``DataSource`` also allows a tensor or a sequence in place of a loader."""

    def test_a_tensor_is_indexed_by_sample(self, inputs):
        manager = ExperimentManager(inputs)

        subset, data_ids = manager.get_data([4, 0])

        assert manager.get_data_ids() == list(range(N_SAMPLES)) and not manager.is_batched
        assert data_ids == [4, 0] and torch.equal(subset, inputs[[4, 0]])

    def test_a_dataset_is_narrowed_to_a_subset(self, inputs, labels):
        manager = ExperimentManager(TensorDataset(inputs, labels))

        subset, _ = manager.get_data([4, 0])

        assert isinstance(subset, Subset) and len(subset) == 2
        assert torch.equal(subset[0][0], inputs[4])

    def test_a_list_is_indexed_item_by_item(self, inputs):
        manager = ExperimentManager(list(inputs))

        subset, _ = manager.get_data([4, 0])

        assert len(subset) == 2 and torch.equal(subset[0], inputs[4])

    def test_samples_of_a_tensor_can_be_collated(self, inputs):
        manager = ExperimentManager(inputs)

        assert torch.equal(manager.batch_data_by_ids([4, 0]), inputs[[4, 0]])

    @pytest.mark.parametrize("as_list", [False, True], ids=["dataset", "list"])
    def test_labelled_samples_can_be_collated(self, inputs, labels, as_list):
        dataset = TensorDataset(inputs, labels)
        manager = ExperimentManager(list(dataset) if as_list else dataset)

        batch_inputs, batch_labels = manager.batch_data_by_ids([4, 0])

        assert torch.equal(batch_inputs, inputs[[4, 0]])
        assert torch.equal(batch_labels, labels[[4, 0]])

    def test_one_sample_of_a_tensor_keeps_its_shape(self):
        # A single channel is part of the sample, not a batch to unpack.
        inputs = torch.arange(6.0).view(3, 1, 2)

        (sample,) = ExperimentManager(inputs).get_data_by_id(1)

        assert torch.equal(sample, inputs[1])


class TestCachedOutputs:
    def test_outputs_come_back_in_the_requested_order(self, manager):
        outputs = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        manager.cache_outputs([0, 2], outputs)

        assert torch.equal(manager.batch_outputs_by_ids([2, 0]), outputs[[1, 0]])
        assert torch.equal(manager.get_output_by_id(2), outputs[1])

    def test_a_missing_output_is_an_error(self, manager):
        manager.cache_outputs([0], torch.ones(1, 2))
        with pytest.raises(KeyError, match="Output for 1"):
            manager.batch_outputs_by_ids([0, 1])

    def test_the_number_of_outputs_must_match_the_ids(self, manager):
        with pytest.raises(AssertionError):
            manager.cache_outputs([0, 1, 2], torch.ones(2, 2))

    def test_flat_outputs_mark_missing_samples_with_none(self, manager):
        manager.cache_outputs([1], torch.ones(1, 2))
        flat = manager.get_flat_outputs()

        assert len(flat) == N_SAMPLES
        assert [value is None for value in flat] == [True, False, True, True, True, True]

    def test_get_data_to_predict_skips_cached_samples(self, manager):
        manager.cache_outputs([0, 1], torch.ones(2, 2))
        _, data_ids = manager.get_data_to_predict([0, 1, 2, 3])
        assert data_ids == [2, 3]


class TestCachedExplanations:
    def test_explanations_are_stored_per_sample_and_explainer(self, manager):
        explanations = torch.arange(8.0).view(2, 4)
        manager.cache_explanations(0, [0, 1], explanations)

        assert torch.equal(manager.batch_explanations_by_ids([1, 0], 0), explanations[[1, 0]])
        assert torch.equal(manager.get_explanation_by_id(1, 0), explanations[1])
        assert manager.get_explanation_by_id(1, 1) is None

    def test_explanations_of_several_inputs_stay_a_tuple(self, manager):
        image_part, text_part = torch.ones(2, 3), torch.zeros(2, 5)
        manager.cache_explanations(0, [0, 1], (image_part, text_part))

        batch = manager.batch_explanations_by_ids([0, 1], 0)
        single = manager.get_explanation_by_id(0, 0)

        assert isinstance(batch, tuple) and len(batch) == 2
        assert torch.equal(batch[0], image_part) and torch.equal(batch[1], text_part)
        assert isinstance(single, tuple)
        assert single[0].shape == (3,) and single[1].shape == (5,)

    def test_the_number_of_explanations_must_match_the_ids(self, manager):
        with pytest.raises(AssertionError):
            manager.cache_explanations(0, [0, 1, 2], torch.ones(2, 4))

    def test_has_explanations_turns_true_after_the_first_one(self, manager):
        manager.add_explainer(object())
        assert not manager.has_explanations

        manager.cache_explanations(0, [3], torch.ones(1, 4))
        assert manager.has_explanations

    def test_flat_explanations_mark_missing_samples_with_none(self, manager):
        manager.cache_explanations(0, [0, 5], torch.ones(2, 4))
        flat = manager.get_flat_explanations(0)

        assert [value is None for value in flat] == [False, True, True, True, True, False]
        assert all(value is None for value in manager.get_flat_explanations(1))

    def test_get_data_to_process_for_explainer_skips_explained_samples(self, manager):
        manager.cache_explanations(0, [0, 1], torch.ones(2, 4))
        _, data_ids = manager.get_data_to_process_for_explainer(0)
        assert data_ids == [2, 3, 4, 5]

    def test_save_explanations_takes_one_entry_per_batch(self, manager, loader):
        batches = [torch.zeros(4, 3), torch.ones(2, 3)]
        manager.save_explanations(batches, loader, list(range(N_SAMPLES)), explainer_id=0)

        flat = manager.get_flat_explanations(0)
        assert [value.sum().item() for value in flat] == [0.0, 0.0, 0.0, 0.0, 3.0, 3.0]


class TestCachedEvaluations:
    def test_evaluations_are_stored_per_combination(self, manager):
        manager.cache_evaluations(0, 1, 2, [0, 1], torch.tensor([0.25, 0.75]))

        assert torch.equal(
            manager.batch_evaluations_by_ids([1, 0], 0, 1, 2), torch.tensor([0.75, 0.25])
        )
        assert manager.get_evaluation_by_id(0, 0, 1, 2).item() == 0.25
        # The same ids in another order name a different combination.
        assert manager.get_evaluation_by_id(0, 0, 2, 1) is None

    def test_flat_evaluations_mark_missing_samples_with_none(self, manager):
        manager.cache_evaluations(0, 0, 0, [2], torch.tensor([1.0]))
        flat = manager.get_flat_evaluations(0, 0, 0)
        assert [value is None for value in flat] == [True, True, False, True, True, True]

    def test_get_data_to_process_for_metric_skips_evaluated_samples(self, manager):
        manager.cache_evaluations(0, 0, 0, [0, 1, 2], torch.ones(3))
        _, data_ids = manager.get_data_to_process_for_metric(0, 0, 0)
        assert data_ids == [3, 4, 5]

    def test_save_evaluations_can_be_read_back_with_the_same_ids(self, manager, loader):
        batches = [torch.zeros(4), torch.ones(2)]
        manager.save_evaluations(
            batches, loader, list(range(N_SAMPLES)),
            explainer_id=0, postprocessor_id=1, metric_id=2,
        )

        flat = manager.get_flat_evaluations(explainer_id=0, postprocessor_id=1, metric_id=2)
        assert all(value is not None for value in flat)


class TestFlattenIfBatched:
    def test_concatenates_the_batches(self, manager, loader):
        flat = manager.flatten_if_batched([torch.zeros(4, 2), torch.ones(2, 2)], loader)
        assert len(flat) == N_SAMPLES and flat[4].sum().item() == 2.0

    def test_a_missing_batch_becomes_one_none_per_sample(self, manager, loader):
        flat = manager.flatten_if_batched([None, torch.ones(2, 2)], loader)
        assert [value is None for value in flat] == [True, True, True, True, False, False]

    def test_tuples_are_regrouped_per_sample(self, manager, loader):
        batches = [(torch.zeros(4, 2), torch.zeros(4)), (torch.ones(2, 2), torch.ones(2))]
        flat = manager.flatten_if_batched(batches, loader)

        assert len(flat) == N_SAMPLES
        assert flat[5][0].shape == (2,) and flat[5][1].item() == 1.0
