import warnings
from typing import Optional, Union, Callable, Tuple

import torch

from pnpxai.core._types import Model
from pnpxai.explainers.base import Explainer
from pnpxai.evaluator.metrics.base import Metric
from pnpxai.utils import format_into_tuple, format_out_tuple_if_single


class Sensitivity(Metric):
    """
    Computes the sensitivity of attributions to small changes of the input.

    Each input is perturbed ``n_iter`` times with uniform noise in ``[-epsilon, epsilon]``,
    and every perturbed input is explained. The sensitivity is the largest change of the
    attributions, relative to their norm,
    ``evaluation = max(norm(attributions - perturbed_attributions[i])) / norm(attributions)``

    Attributions that are zero everywhere have no norm to divide by. Their change is then
    taken as it is, as in Captum.

    Args:
        model (Model): The model used for evaluation
        explainer (Optional[Union[Explainer, Callable]]): The explainer used for evaluation. It can be an instance of ``Explainer`` or any callable returning attributions from inputs and targets.
        n_iter (Optional[int]): The number of iterations for perturbation.
        epsilon (Optional[float]): The magnitude of random uniform noise.
    """
    def __init__(
        self,
        model: Model,
        explainer: Optional[Union[Explainer, Callable]] = None,
        n_iter: Optional[int] = 8,
        epsilon: Optional[float] = 0.2,
    ):
        super().__init__(model, explainer)
        self.n_iter = n_iter
        self.epsilon = epsilon

    def evaluate(
        self,
        inputs: Union[torch.Tensor, Tuple[torch.Tensor]],
        targets: torch.Tensor,
        attributions: Optional[Union[torch.Tensor, Tuple[torch.Tensor]]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor]]:
        """
        Args:
            inputs (Union[torch.Tensor, Tuple[torch.Tensor]]): The input data. Of a tuple of inputs, the floating point ones are perturbed.
            targets (torch.Tensor): The target labels for the inputs.
            attributions (Optional[Union[torch.Tensor, Tuple[torch.Tensor]]]): The attributions of the inputs.

        Returns:
            Union[torch.Tensor, Tuple[torch.Tensor]]: The result of the metric evaluation. For a tuple of
                attributions, as of a model with several inputs, a tuple with one tensor for each.
        """
        if self.explainer is None:
            warnings.warn('[Sensitivity] explainer is not provided. Please set explainer before evaluate.')
        explain_func = self.explainer.attribute if isinstance(self.explainer, Explainer) else self.explainer
        if attributions is None:
            attributions = self._postprocess(explain_func(inputs, targets))
        attributions = tuple(attr.to(self.device) for attr in format_into_tuple(attributions))

        is_multi_input = isinstance(inputs, (tuple, list))
        inputs = format_into_tuple(inputs)
        if not any(inp.is_floating_point() for inp in inputs):
            raise ValueError('[Sensitivity] There is no floating point input to perturb.')

        evaluations = tuple([] for _ in attributions)
        for idx, target in enumerate(targets):
            perturbed = tuple(self._perturb(inp[idx]) for inp in inputs)
            # Get perturbed attribution results
            perturbed_attrs = self._postprocess(explain_func(
                perturbed if is_multi_input else perturbed[0],
                target.repeat(self.n_iter),
            ))
            # Get maximum of the difference between the perturbed attribution and the original attribution
            for evals, attrs, perturbed_attr in zip(
                evaluations, attributions, format_into_tuple(perturbed_attrs),
            ):
                attr = attrs[idx]
                attr_norm = torch.linalg.norm(attr)
                if attr_norm == 0:
                    # 0 / 0 would leave the score undefined
                    attr_norm = torch.ones_like(attr_norm)
                attr_diff = attr - perturbed_attr.to(self.device)
                evals.append(max([torch.linalg.norm(diff)/attr_norm for diff in attr_diff]))
        evaluations = tuple(torch.stack(evals).to(self.device) for evals in evaluations)
        return format_out_tuple_if_single(evaluations)

    def _perturb(self, sample: torch.Tensor) -> torch.Tensor:
        perturbed = torch.stack([sample]*self.n_iter).to(self.device)
        if not perturbed.is_floating_point():
            # Token ids and other discrete inputs are repeated as they are
            return perturbed
        # Add random uniform noise which ranges [-epsilon, epsilon]
        noise = torch.rand_like(perturbed) * self.epsilon * 2 - self.epsilon
        return perturbed + noise

    def _postprocess(
        self, attributions: Union[torch.Tensor, Tuple[torch.Tensor]],
    ) -> Union[torch.Tensor, Tuple[torch.Tensor]]:
        # Attributions given to the metric by an experiment are postprocessed.
        # The attributions of the perturbed inputs are postprocessed the same
        # way, so that the two are comparable.
        if self.postprocessor is None:
            return attributions
        postprocessed = tuple(
            postprocessor(attrs) for postprocessor, attrs in zip(
                format_into_tuple(self.postprocessor),
                format_into_tuple(attributions),
            )
        )
        return format_out_tuple_if_single(postprocessed)

