"""Integration tests: ``Experiment`` wiring the manager, cache, explainers,
post-processors and metrics together.

A spy explainer and a counting model and metric show what is computed and
what is taken from the cache.
"""

import pytest
import torch

from pnpxai import Experiment
from pnpxai.core.modality import ImageModality
from pnpxai.evaluator.metrics import Complexity, MuFidelity, Sensitivity
from pnpxai.explainers import Explainer, Gradient
from pnpxai.explainers.utils.postprocess import Identity, PostProcessor
from tests.toy_models import CountingCNN, labelled_loader, quadrant_images

N_SAMPLES = 8
RESULT_KEYS = {
    "inputs", "labels", "outputs", "targets", "explainer", "explanation",
    "postprocessor", "postprocessed", "metric", "evaluation",
}


class DoublingExplainer(Explainer):
    """Returns twice the input and records the size of every batch it explains."""

    def __init__(self, model):
        super().__init__(model)
        self.batch_sizes = []

    def attribute(self, inputs, targets):
        self.batch_sizes.append(len(inputs))
        return inputs * 2.0


class ConstantExplainer(Explainer):
    """An explanation that does not depend on the input at all."""

    def attribute(self, inputs, targets):
        return torch.ones_like(inputs)


class CountingComplexity(Complexity):
    """Complexity that records the size of every batch it evaluates."""

    def __init__(self, model):
        super().__init__(model)
        # A list survives the shallow copy that set_explainer makes.
        self.batch_sizes = []

    def evaluate(self, inputs, targets, attributions=None):
        self.batch_sizes.append(len(inputs))
        return super().evaluate(inputs, targets, attributions)


def make_experiment(model, loader, **overrides):
    settings = dict(
        model=model,
        data=loader,
        modality=ImageModality(),
        explainers=[DoublingExplainer(model), Gradient(model)],
        postprocessors=[
            PostProcessor.from_name("sumpos", "identity", channel_dim=1),
            PostProcessor.from_name("l1norm", "minmax", channel_dim=1),
        ],
        metrics=[CountingComplexity(model), MuFidelity(model, n_perturb=8)],
        input_extractor=lambda batch: batch[0],
        label_extractor=lambda batch: batch[-1],
        target_extractor=lambda outputs: outputs.argmax(-1),
    )
    settings.update(overrides)
    return Experiment(**settings)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return CountingCNN().eval()


@pytest.fixture
def images():
    return quadrant_images(N_SAMPLES)


@pytest.fixture
def labels():
    return torch.arange(N_SAMPLES) % 3


@pytest.fixture
def loader(images):
    return labelled_loader(images, n_classes=3, batch_size=4)


@pytest.fixture
def experiment(model, loader):
    return make_experiment(model, loader)


class TestRunBatch:
    def test_returns_the_documented_results(self, experiment):
        assert set(experiment.run_batch(0, 0, 0, data_ids=[0, 1])) == RESULT_KEYS

    def test_results_describe_the_requested_samples_in_order(
        self, experiment, model, images, labels
    ):
        data_ids = [4, 1, 6]
        result = experiment.run_batch(0, 0, 0, data_ids=data_ids)

        assert torch.equal(result["inputs"], images[data_ids])
        assert torch.equal(result["labels"], labels[data_ids])
        assert torch.allclose(result["outputs"], model(images[data_ids]), atol=1e-6)
        assert torch.equal(result["targets"], result["outputs"].argmax(-1))

    def test_run_batch_without_data_ids_uses_every_sample(self, experiment):
        result = experiment.run_batch(0, 0, 0)
        assert result["evaluation"].shape == (N_SAMPLES,)

    def test_each_stage_feeds_the_next(self, experiment, model):
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])

        assert torch.equal(result["explanation"], result["inputs"] * 2.0)
        assert torch.equal(result["postprocessed"], result["postprocessor"](result["explanation"]))
        expected = Complexity(model).evaluate(
            result["inputs"], result["targets"], result["postprocessed"]
        )
        assert torch.equal(result["evaluation"], expected)

    def test_returns_the_components_registered_under_the_ids(self, experiment):
        result = experiment.run_batch(1, 1, 1, data_ids=[0])

        assert result["explainer"] is experiment.manager.get_explainer_by_id(1)
        assert result["postprocessor"] is experiment.manager.get_postprocessor_by_id(1)
        assert result["metric"] is experiment.manager.get_metric_by_id(1)
        assert isinstance(result["explainer"], Gradient)

    def test_explains_the_predicted_class_by_default(self, experiment):
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2, 3])
        assert torch.equal(result["targets"], result["outputs"].argmax(-1))

    def test_target_labels_explains_the_labels_instead(self, model, loader, labels):
        experiment = make_experiment(model, loader, target_labels=True)
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2, 3])
        assert torch.equal(result["targets"], labels[:4])

    def test_a_custom_target_extractor_chooses_the_targets(self, model, loader):
        experiment = make_experiment(
            model, loader, target_extractor=lambda outputs: outputs.argmin(-1)
        )
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2, 3])
        assert torch.equal(result["targets"], result["outputs"].argmin(-1))

    def test_labels_default_to_the_last_element_of_a_batch(self, model, loader, labels):
        experiment = make_experiment(model, loader, label_extractor=None)
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1])
        assert torch.equal(result["labels"], labels[:2])

    def test_different_post_processors_give_different_maps(self, experiment):
        pooled_positive = experiment.run_batch(1, 0, 0, data_ids=[0, 1])["postprocessed"]
        pooled_absolute = experiment.run_batch(1, 1, 0, data_ids=[0, 1])["postprocessed"]

        assert pooled_positive.shape == pooled_absolute.shape == (2, 16, 16)
        assert not torch.allclose(pooled_positive, pooled_absolute)


class TestCaching:
    def test_explanations_are_computed_once(self, experiment):
        spy = experiment.manager.get_explainer_by_id(0)

        first = experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        second = experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])

        assert spy.batch_sizes == [3]
        assert torch.equal(first["explanation"], second["explanation"])
        assert torch.equal(first["evaluation"], second["evaluation"])

    def test_only_missing_samples_are_explained(self, experiment):
        spy = experiment.manager.get_explainer_by_id(0)

        experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        experiment.run_batch(0, 0, 0, data_ids=[2, 3, 4])

        assert spy.batch_sizes == [3, 2]

    def test_another_post_processor_or_metric_reuses_the_explanation(self, experiment):
        spy = experiment.manager.get_explainer_by_id(0)

        experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        experiment.run_batch(0, 1, 0, data_ids=[0, 1, 2])
        experiment.run_batch(0, 0, 1, data_ids=[0, 1, 2])

        assert spy.batch_sizes == [3]

    def test_each_explainer_has_its_own_explanations(self, experiment):
        spy = experiment.manager.get_explainer_by_id(0)

        from_spy = experiment.run_batch(0, 0, 0, data_ids=[0, 1])["explanation"]
        from_gradient = experiment.run_batch(1, 0, 0, data_ids=[0, 1])["explanation"]

        assert spy.batch_sizes == [2]
        assert not torch.allclose(from_spy, from_gradient)

    def test_predictions_are_computed_once(self, experiment, model):
        # Neither the spy explainer nor Complexity runs the model.
        experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        assert model.n_samples_seen == 3

        experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        assert model.n_samples_seen == 3

        experiment.run_batch(0, 0, 0, data_ids=[2, 3, 4])
        assert model.n_samples_seen == 5

    def test_evaluations_are_computed_once_per_combination(self, experiment):
        metric = experiment.manager.get_metric_by_id(0)

        experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        assert metric.batch_sizes == [3]

        experiment.run_batch(0, 1, 0, data_ids=[0, 1, 2])
        experiment.run_batch(1, 0, 0, data_ids=[0, 1, 2])
        assert metric.batch_sizes == [3, 3, 3]

    def test_cached_results_are_kept_on_the_cpu(self, experiment):
        result = experiment.run_batch(0, 0, 0, data_ids=[0])
        assert result["explanation"].device.type == "cpu"
        assert result["outputs"].device.type == "cpu"


class TestStages:
    def test_the_stages_can_be_run_one_at_a_time(self, experiment):
        assert experiment.predict_batch([5]).shape == (1, 3)
        assert experiment.explain_batch([5], explainer_id=1).shape == (1, 3, 16, 16)
        assert experiment.postprocess_batch([5], explainer_id=1, postprocessor_id=0).shape == (
            1, 16, 16,
        )
        assert experiment.evaluate_batch(
            [5], explainer_id=1, postprocessor_id=0, metric_id=0
        ).shape == (1,)

    def test_explaining_labels_needs_no_prediction(self, model, loader, images):
        experiment = make_experiment(model, loader, target_labels=True)

        explanations = experiment.explain_batch([0, 1], explainer_id=0)

        assert torch.equal(explanations, images[:2] * 2.0)
        assert model.n_samples_seen == 0

    def test_explaining_predictions_runs_the_model_when_needed(self, experiment, images):
        explanations = experiment.explain_batch([0, 1], explainer_id=0)
        assert torch.equal(explanations, images[:2] * 2.0)


class TestFlattenedResults:
    def test_nothing_is_cached_before_the_first_run(self, experiment):
        assert all(output is None for output in experiment.get_outputs_flattened())
        assert all(
            explanation is None
            for per_explainer in experiment.get_explanations_flattened()
            for explanation in per_explainer
        )
        assert not experiment.has_explanations

    def test_inputs_and_labels_cover_the_whole_dataset(self, experiment, images, labels):
        flat_inputs = experiment.get_inputs_flattened()
        flat_labels = experiment.get_labels_flattened()

        assert len(flat_inputs) == len(flat_labels) == N_SAMPLES
        assert all(torch.equal(flat, image) for flat, image in zip(flat_inputs, images))
        assert [label.item() for label in flat_labels] == labels.tolist()

    def test_all_inputs_ignore_the_selected_ids(self, experiment):
        experiment.manager.set_data_ids([0, 1])

        assert len(experiment.get_inputs_flattened()) == 2
        assert len(experiment.get_all_inputs_flattened()) == N_SAMPLES

    def test_targets_are_the_labels_when_labels_are_explained(self, model, loader, labels):
        experiment = make_experiment(model, loader, target_labels=True)

        targets = experiment.get_targets_flattened([5, 1])

        assert [target.item() for target in targets] == labels[[5, 1]].tolist()

    def test_results_are_listed_per_sample_with_gaps_for_missing_ones(self, experiment):
        experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        missing = [False, False, False, True, True, True, True, True]

        assert [output is None for output in experiment.get_outputs_flattened()] == missing

        explanations = experiment.get_explanations_flattened()
        assert len(explanations) == 2
        assert [explanation is None for explanation in explanations[0]] == missing
        assert all(explanation is None for explanation in explanations[1])
        assert experiment.has_explanations

    def test_evaluations_are_nested_by_explainer_post_processor_and_metric(self, experiment):
        experiment.run_batch(0, 1, 0, data_ids=[0, 1, 2])
        evaluations = experiment.get_evaluations_flattened()

        assert (len(evaluations), len(evaluations[0]), len(evaluations[0][0])) == (2, 2, 2)
        assert len(evaluations[0][1][0]) == N_SAMPLES
        assert [value is None for value in evaluations[0][1][0]] == [False] * 3 + [True] * 5
        assert all(value is None for value in evaluations[0][0][0])

    def test_targets_of_one_batch_are_listed_per_sample(self, experiment):
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1, 2])
        targets = experiment.get_targets_flattened([0, 1, 2])

        assert [target.item() for target in targets] == result["targets"].tolist()

    def test_targets_of_several_batches_are_listed_per_sample(self, experiment):
        data_ids = [0, 1, 2, 3, 4, 5]
        experiment.predict_batch(data_ids)
        assert len(experiment.get_targets_flattened(data_ids)) == 6


class TestDataSources:
    """``data`` may be a dataset, a list of samples or a tensor of inputs as well."""

    DATA_IDS = [4, 1]

    @pytest.mark.parametrize("as_list", [False, True], ids=["dataset", "list"])
    def test_labelled_samples_give_the_results_of_their_loader(
        self, model, loader, experiment, as_list
    ):
        data = list(loader.dataset) if as_list else loader.dataset
        expected = experiment.run_batch(1, 0, 0, self.DATA_IDS)

        result = make_experiment(model, data).run_batch(1, 0, 0, self.DATA_IDS)

        for key in ("inputs", "labels", "outputs", "targets", "explanation", "evaluation"):
            assert torch.equal(result[key], expected[key])

    def test_a_tensor_of_inputs_gives_the_results_of_a_loader(self, model, images, experiment):
        expected = experiment.run_batch(1, 0, 0, self.DATA_IDS)
        from_tensor = make_experiment(
            model,
            images,
            input_extractor=lambda batch: batch,
            label_extractor=lambda batch: None,
        )

        result = from_tensor.run_batch(1, 0, 0, self.DATA_IDS)

        assert result["labels"] is None
        for key in ("inputs", "outputs", "targets", "explanation", "evaluation"):
            assert torch.equal(result[key], expected[key])

    def test_every_sample_of_a_tensor_is_used_by_default(self, model, images):
        experiment = make_experiment(model, images, input_extractor=lambda batch: batch)
        assert experiment.run_batch(0, 0, 0)["evaluation"].shape == (N_SAMPLES,)


class TestRanks:
    def test_explainers_can_be_ranked_by_their_evaluations(self, model, loader):
        # Complexity is better when lower, so the explainer with the lower
        # score on a sample gets rank 0 for it.
        experiment = make_experiment(model, loader, metrics=[Complexity(model)])
        data_ids = list(range(N_SAMPLES))
        scores = torch.stack([
            experiment.run_batch(explainer_id, 0, 0, data_ids)["evaluation"]
            for explainer_id in (0, 1)
        ])

        ranks = experiment.get_explainers_ranks()

        assert torch.equal(torch.tensor(ranks), scores.argsort(0).argsort(0))

    def test_ranks_use_the_evaluations_of_the_chosen_post_processor(self, model, loader):
        experiment = make_experiment(model, loader, metrics=[Complexity(model)])
        data_ids = list(range(N_SAMPLES))
        scores = torch.stack([
            experiment.run_batch(explainer_id, 1, 0, data_ids)["evaluation"]
            for explainer_id in (0, 1)
        ])

        ranks = experiment.get_explainers_ranks(postprocessor_id=1)

        assert torch.equal(torch.tensor(ranks), scores.argsort(0).argsort(0))


class TestSensitivity:
    """Sensitivity explains noisy copies of every sample. It is given the
    post-processor of the experiment, so that it compares like with like.
    """

    def test_a_constant_explanation_is_not_sensitive_after_pooling(self, model, loader):
        experiment = make_experiment(
            model, loader, explainers=[ConstantExplainer(model)], metrics=[Sensitivity(model)]
        )
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1])
        assert torch.equal(result["evaluation"], torch.zeros(2))

    def test_a_constant_explanation_is_not_sensitive_without_pooling(self, model, loader):
        experiment = make_experiment(
            model,
            loader,
            explainers=[ConstantExplainer(model)],
            postprocessors=[PostProcessor(Identity(), Identity())],
            metrics=[Sensitivity(model)],
        )
        result = experiment.run_batch(0, 0, 0, data_ids=[0, 1])
        assert torch.equal(result["evaluation"], torch.zeros(2))
