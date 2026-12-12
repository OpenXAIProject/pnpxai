from typing import Optional, Tuple, Union

import torch
import numpy as np
from torchvision.transforms.functional import rgb_to_grayscale
from scipy.stats import entropy

from pnpxai.core._types import Model
from pnpxai.explainers.base import Explainer
from pnpxai.evaluator.metrics.base import Metric
from pnpxai.utils import format_into_tuple, format_out_tuple_if_single


class Complexity(Metric):
    """
    Computes the complexity of attributions.

    Given `attributions`, calculates a fractional contribution distribution `prob_mass`,
    ``prob_mass[i] = hist[i] / sum(hist)``. where ``hist[i] = histogram(attributions[i])``.

    The complexity is defined by the entropy,
    ``evaluation = -sum(hist * ln(hist))``


    Args:
        model (Model): The model used for evaluation
        explainer (Optional[Explainer]): The explainer used for evaluation.
        n_bins (int): The number of bins for histogram computation.

    Reference:
        U. Bhatt, A. Weller, and J. M. F. Moura. Evaluating and aggregating feature-based model attributions. In Proceedings of the IJCAI (2020).
    """

    def __init__(
        self, model: Model, explainer: Optional[Explainer] = None, n_bins: int = 10
    ):
        super().__init__(model, explainer)
        self.n_bins = n_bins

    def evaluate(
        self,
        inputs: Union[torch.Tensor, Tuple[torch.Tensor]],
        targets: torch.Tensor,
        attributions: Optional[Union[torch.Tensor, Tuple[torch.Tensor]]] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor]]:
        """
        Evaluate the explainer's complexity based on their probability masses.

        Args:
            inputs (Optional[Union[Tensor, Tuple[Tensor]]]): The input tensors to the model.
            targets (Optional[Tensor]): The target labels for the inputs.
            attributions (Optional[Union[Tensor, Tuple[Tensor]]]): The attributions for the inputs.

        Returns:
            Union[Tensor, Tuple[Tensor]]: A tensor of the complexity evaluations. For a tuple of
                attributions, as of a model with several inputs, a tuple with one tensor for each.
        """
        attributions = self._get_attributions(inputs, targets, attributions)
        evaluations = tuple(
            self._evaluate_attributions(attrs) for attrs in format_into_tuple(attributions)
        )
        return format_out_tuple_if_single(evaluations)

    def _evaluate_attributions(self, attributions: torch.Tensor) -> torch.Tensor:
        assert attributions.ndim in [2, 3, 4], "Must have 1D, 2D or 3D attributions"
        if attributions.ndim == 4:
            attributions = rgb_to_grayscale(attributions)
        evaluations = []
        for attr in attributions:
            hist, _ = np.histogram(attr.detach().cpu(), bins=self.n_bins)
            prob_mass = hist / hist.sum()
            evaluations.append(entropy(prob_mass))
        return torch.tensor(evaluations)
