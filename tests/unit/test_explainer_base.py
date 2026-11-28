"""Unit tests for the ``Explainer`` base class, using a trivial subclass."""

import pytest
import torch
from torch import nn

from pnpxai.explainers.base import Explainer
from pnpxai.explainers.utils.baselines import MeanBaselineFunction
from pnpxai.explainers.utils.feature_masks import NoMask1d


class _Scaling(Explainer):
    """Returns the input times a factor; enough to exercise the base class."""

    def __init__(
        self,
        model,
        factor=1.0,
        baseline_fn=None,
        feature_mask_fn=None,
        forward_arg_extractor=None,
        additional_forward_arg_extractor=None,
    ):
        super().__init__(model, forward_arg_extractor, additional_forward_arg_extractor)
        self.factor = factor
        self.baseline_fn = baseline_fn
        self.feature_mask_fn = feature_mask_fn

    def attribute(self, inputs, targets):
        return inputs * self.factor


@pytest.fixture
def model():
    return nn.Linear(4, 2)


class TestConstruction:
    def test_the_base_class_is_abstract(self, model):
        with pytest.raises(TypeError):
            Explainer(model)

    def test_puts_the_model_in_evaluation_mode(self, model):
        model.train()
        explainer = _Scaling(model)
        assert explainer.model is model and not model.training

    def test_reports_the_device_of_the_model(self, model):
        assert _Scaling(model).device == next(model.parameters()).device

    def test_class_level_defaults(self, model):
        explainer = _Scaling(model)
        assert explainer.EXPLANATION_TYPE == "attribution"
        assert explainer.SUPPORTED_MODULES == []
        assert explainer.get_tunables() == {}


class TestCopying:
    def test_copy_shares_the_model(self, model):
        explainer = _Scaling(model, factor=2.0)
        clone = explainer.copy()
        assert clone is not explainer and clone.model is model
        assert clone.factor == 2.0

    def test_set_kwargs_returns_a_changed_copy(self, model):
        explainer = _Scaling(model, factor=2.0)
        changed = explainer.set_kwargs(factor=5.0)

        assert changed is not explainer
        assert (explainer.factor, changed.factor) == (2.0, 5.0)
        inputs = torch.ones(1, 4)
        assert torch.equal(changed.attribute(inputs, None), inputs * 5.0)

    def test_repr_shows_settings_but_not_the_model(self, model):
        assert repr(_Scaling(model, factor=2.0)) == "_Scaling(factor=2.0)"
        assert repr(_Scaling(model, factor=2.0, baseline_fn="zeros")) == (
            "_Scaling(factor=2.0, baseline_fn=zeros)"
        )


class TestForwardArgumentExtraction:
    def test_passes_inputs_through_by_default(self, model):
        inputs = torch.ones(2, 4)
        forward_args, additional = _Scaling(model)._extract_forward_args(inputs)
        assert forward_args is inputs and additional is None

    def test_applies_both_extractors(self, model):
        explainer = _Scaling(
            model,
            forward_arg_extractor=lambda inputs: inputs[0],
            additional_forward_arg_extractor=lambda inputs: inputs[1:],
        )
        ids, mask, token_types = torch.zeros(2, 4), torch.ones(2, 4), torch.zeros(2, 4)

        forward_args, additional = explainer._extract_forward_args((ids, mask, token_types))

        assert forward_args is ids
        assert additional[0] is mask and additional[1] is token_types


class TestBaselines:
    def test_no_baseline_function_gives_no_baseline(self, model):
        assert _Scaling(model)._get_baselines(torch.ones(2, 4)) is None

    def test_a_method_name_is_resolved(self, model):
        baseline = _Scaling(model, baseline_fn="zeros")._get_baselines(torch.ones(2, 4))
        assert torch.equal(baseline, torch.zeros(2, 4))

    def test_a_function_instance_is_applied(self, model):
        inputs = torch.arange(8.0).view(2, 4)
        explainer = _Scaling(model, baseline_fn=MeanBaselineFunction(dim=1))
        assert torch.allclose(
            explainer._get_baselines(inputs), inputs.mean(1, keepdim=True).expand_as(inputs)
        )

    def test_one_baseline_per_forward_argument(self, model):
        explainer = _Scaling(model, baseline_fn=("zeros", MeanBaselineFunction(dim=1)))
        first, second = torch.ones(2, 4), torch.arange(8.0).view(2, 4)

        baselines = explainer._get_baselines((first, second))

        assert isinstance(baselines, tuple) and len(baselines) == 2
        assert torch.equal(baselines[0], torch.zeros(2, 4))
        assert torch.allclose(baselines[1], second.mean(1, keepdim=True).expand_as(second))

    def test_counts_must_match(self, model):
        explainer = _Scaling(model, baseline_fn=("zeros", "zeros"))
        with pytest.raises(AssertionError):
            explainer._get_baselines(torch.ones(2, 4))

    def test_an_unknown_method_name_is_rejected(self, model):
        with pytest.raises(ValueError):
            _Scaling(model, baseline_fn="no_such_baseline")._get_baselines(torch.ones(2, 4))


class TestFeatureMasks:
    def test_no_mask_function_gives_no_mask(self, model):
        assert _Scaling(model)._get_feature_masks(torch.ones(2, 4)) is None

    def test_a_method_name_is_resolved(self, model):
        explainer = _Scaling(model, feature_mask_fn="no_mask_1d")
        mask = explainer._get_feature_masks(torch.ones(2, 4))
        assert torch.equal(mask, torch.arange(4).expand(2, 4))

    def test_masks_of_several_inputs_do_not_share_feature_ids(self, model):
        explainer = _Scaling(model, feature_mask_fn=(NoMask1d(), NoMask1d()))
        first, second = explainer._get_feature_masks((torch.ones(2, 4), torch.ones(2, 3)))

        assert torch.equal(first, torch.arange(4).expand(2, 4))
        # The second mask continues where the first one stopped.
        assert torch.equal(second, torch.arange(4, 7).expand(2, 3))
