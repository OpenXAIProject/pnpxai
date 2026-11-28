"""Feature tests: the manual setup from the README, and plugging user-defined
explainers, metrics, post-processors and data formats into an experiment.

This is the "plug and play" promise: anything that follows the small
``Explainer`` or ``Metric`` interface takes part in ``run_batch`` and
``optimize`` like the built-in components do.
"""

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import pnpxai
from pnpxai import AutoExplanationForImageClassification, Experiment
from pnpxai.core.detector.types import Convolution, Linear
from pnpxai.core.modality import ImageModality
from pnpxai.evaluator.metrics import Complexity, Metric, MuFidelity
from pnpxai.explainers import Explainer, Gradient, LRPEpsilonPlus
from pnpxai.explainers.utils.function_selectors import FunctionSelector
from pnpxai.explainers.utils.postprocess import Identity, L1Norm, PostProcessor
from tests.toy_models import SmallCNN, labelled_loader, quadrant_images

DATA_IDS = [0, 1, 2, 3]


class PowerGradient(Explainer):
    """A user-defined explainer with one tunable parameter."""

    SUPPORTED_MODULES = [Linear, Convolution]

    def __init__(self, model, power=1.0):
        super().__init__(model)
        self.power = power

    def attribute(self, inputs, targets):
        gradients = Gradient(self.model).attribute(inputs, targets)
        return gradients.sign() * gradients.abs() ** self.power

    def get_tunables(self):
        return {"power": (float, {"low": 0.5, "high": 2.0, "step": 0.5})}


class Concentration(Metric):
    """A user-defined metric: the share of a map's mass held by its largest value."""

    def evaluate(self, inputs, targets, attributions=None):
        attributions = self._get_attributions(inputs, targets, attributions)
        mass = attributions.abs().flatten(1)
        return mass.amax(1) / mass.sum(1)


class DictDataset(Dataset):
    """Samples as dictionaries, which the default extractors cannot read."""

    def __init__(self, images, labels):
        self.images, self.labels = images, labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return {"image": self.images[index], "label": self.labels[index]}


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SmallCNN().eval()


@pytest.fixture
def images():
    return quadrant_images(8)


@pytest.fixture
def loader(images):
    return labelled_loader(images, n_classes=3, batch_size=4)


def extractors():
    return dict(
        input_extractor=lambda batch: batch[0],
        label_extractor=lambda batch: batch[-1],
        target_extractor=lambda outputs: outputs.argmax(-1),
    )


def test_the_documented_entry_points_are_importable_from_the_package():
    for name in (
        "Experiment",
        "AutoExplanation",
        "AutoExplanationForImageClassification",
        "AutoExplanationForTextClassification",
        "AutoExplanationForTSClassification",
        "AutoExplanationForVisualQuestionAnswering",
        "XaiRecommender",
        "detect_model_architecture",
    ):
        assert hasattr(pnpxai, name)


class TestReadmeManualSetup:
    def test_the_example_runs_as_written(self, model, loader):
        explainer = LRPEpsilonPlus(model)
        metric = MuFidelity(model, explainer)

        experiment = Experiment(
            model=model,
            data=loader,
            modality=ImageModality(),
            explainers=[explainer],
            postprocessors=[Identity()],
            metrics=[metric],
            **extractors(),
        )
        result = experiment.run_batch(
            explainer_id=0, postprocessor_id=0, metric_id=0, data_ids=[0, 1]
        )

        assert result["explainer"] is explainer
        assert result["explanation"].shape == (2, 3, 16, 16)
        assert torch.equal(result["postprocessed"], result["explanation"])
        assert result["evaluation"].shape == (2,)

    def test_only_the_listed_components_are_used(self, model, loader):
        experiment = Experiment(
            model=model,
            data=loader,
            modality=ImageModality(),
            explainers=[Gradient(model)],
            postprocessors=[PostProcessor.from_name("l1norm", "identity", channel_dim=1)],
            metrics=[Complexity(model)],
            **extractors(),
        )

        assert len(experiment.manager.explainers) == 1
        assert len(experiment.manager.postprocessors) == 1
        assert len(experiment.manager.metrics) == 1
        assert experiment.run_batch(0, 0, 0, DATA_IDS)["postprocessed"].shape == (4, 16, 16)


class TestUserDefinedExplainer:
    @pytest.fixture
    def experiment(self, model, loader):
        return AutoExplanationForImageClassification(model, loader, **extractors())

    def test_can_be_added_next_to_the_recommended_ones(self, experiment, model):
        added = experiment.manager.add_explainer(PowerGradient(model, power=2.0))

        result = experiment.run_batch(added, 0, 3, DATA_IDS)

        assert added == len(experiment.manager.explainers) - 1
        assert isinstance(result["explainer"], PowerGradient)
        assert result["explanation"].shape == (4, 3, 16, 16)
        assert result["evaluation"].shape == (4,)

    def test_its_tunables_are_searched_by_optimize(self, experiment, model):
        added = experiment.manager.add_explainer(PowerGradient(model))
        experiment.predict_batch(DATA_IDS)

        optimized = experiment.optimize(
            data_ids=DATA_IDS,
            explainer_id=added,
            metric_id=1,
            direction="maximize",
            sampler="random",
            n_trials=4,
            seed=0,
        )

        assert isinstance(optimized.explainer, PowerGradient)
        assert all(
            trial.params["explainer.power"] in (0.5, 1.0, 1.5, 2.0)
            for trial in optimized.study.trials
        )
        assert optimized.explainer.power == optimized.study.best_params["explainer.power"]


class TestUserDefinedMetric:
    def test_scores_the_post_processed_maps(self, model, loader):
        experiment = Experiment(
            model=model,
            data=loader,
            modality=ImageModality(),
            explainers=[Gradient(model)],
            postprocessors=[PostProcessor.from_name("l1norm", "identity", channel_dim=1)],
            metrics=[Concentration(model)],
            **extractors(),
        )

        result = experiment.run_batch(0, 0, 0, DATA_IDS)

        mass = result["postprocessed"].flatten(1)
        assert torch.allclose(result["evaluation"], mass.amax(1) / mass.sum(1))

    def test_can_be_the_objective_of_optimize(self, model, loader):
        experiment = AutoExplanationForImageClassification(model, loader, **extractors())
        concentration = experiment.manager.add_metric(Concentration(model))
        gradient = [type(explainer) for explainer in experiment.manager.explainers].index(Gradient)
        experiment.predict_batch(DATA_IDS)

        optimized = experiment.optimize(
            DATA_IDS, gradient, concentration, direction="maximize", sampler="random",
            n_trials=6, seed=0,
        )

        values = [trial.value for trial in optimized.study.trials if trial.value is not None]
        assert optimized.study.best_value == max(values)
        assert all(0 < value <= len(DATA_IDS) for value in values)


class TestUserDefinedPostProcessing:
    def test_a_modality_with_its_own_selector_limits_the_search(self, model, loader):
        pooling = FunctionSelector({"l1norm": L1Norm}, default_kwargs={"channel_dim": 1})
        experiment = Experiment(
            model=model,
            data=loader,
            modality=ImageModality(pooling_fn_selector=pooling),
            explainers=[Gradient(model)],
            postprocessors=[PostProcessor.from_name("l1norm", "identity", channel_dim=1)],
            metrics=[Complexity(model)],
            **extractors(),
        )
        experiment.predict_batch(DATA_IDS)

        optimized = experiment.optimize(
            DATA_IDS, 0, 0, direction="minimize", sampler="random", n_trials=4, seed=0
        )

        assert {
            trial.params["postprocessor.pooling_fn.method"] for trial in optimized.study.trials
        } == {"l1norm"}
        assert isinstance(optimized.postprocessor.pooling_fn, L1Norm)


class TestOtherDataFormats:
    def test_dictionary_batches_work_with_matching_extractors(self, model, images):
        labels = torch.arange(len(images)) % 3
        loader = DataLoader(DictDataset(images, labels), batch_size=4)
        experiment = AutoExplanationForImageClassification(
            model,
            loader,
            input_extractor=lambda batch: batch["image"],
            label_extractor=lambda batch: batch["label"],
            target_extractor=lambda outputs: outputs.argmax(-1),
        )

        result = experiment.run_batch(1, 0, 3, [6, 1])

        assert torch.equal(result["inputs"], images[[6, 1]])
        assert torch.equal(result["labels"], labels[[6, 1]])
        assert result["evaluation"].shape == (2,)

    def test_a_shuffling_loader_still_addresses_samples_by_dataset_index(self, model, images):
        loader = DataLoader(
            labelled_loader(images, n_classes=3).dataset, batch_size=4, shuffle=True
        )
        experiment = AutoExplanationForImageClassification(model, loader, **extractors())

        result = experiment.run_batch(1, 0, 3, [3, 0])

        assert torch.equal(result["inputs"], images[[3, 0]])
