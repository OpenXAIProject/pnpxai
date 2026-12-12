"""Unit tests for the layer gradients of ``pnpxai.explainers.zennit.attribution``.

``compute_layer_gradients_and_eval_with_noise`` adapts the function of the
same name in Captum: it adds noise to the output of the layer before the
gradient is taken, which the layer variants of SmoothGrad and VarGrad need.
Without noise the two have to agree.
"""

import pytest
import torch
from captum._utils.gradient import compute_layer_gradients_and_eval

from pnpxai.explainers.zennit.attribution import compute_layer_gradients_and_eval_with_noise
from tests.toy_models import SmallCNN, quadrant_images


@pytest.fixture
def model():
    torch.manual_seed(0)
    return SmallCNN().eval()


@pytest.fixture
def arguments(model):
    return {
        "forward_fn": model,
        "layer": model.relu1,
        "inputs": (quadrant_images(2).requires_grad_(),),
        "target_ind": torch.tensor([0, 1]),
    }


def assert_equal(results, expected):
    assert len(results) == len(expected)
    for result, reference in zip(results, expected):
        assert len(result) == len(reference)
        assert all(torch.equal(ours, theirs) for ours, theirs in zip(result, reference))


def test_without_noise_the_gradients_and_the_layer_output_are_those_of_captum(arguments):
    results = compute_layer_gradients_and_eval_with_noise(noise_level=0.0, **arguments)

    assert_equal(results, compute_layer_gradients_and_eval(**arguments))


def test_a_selected_neuron_adds_its_gradient_with_respect_to_the_input(arguments):
    # The neuron of the layer output at channel 1, row 2, column 3.
    arguments["gradient_neuron_selector"] = (1, 2, 3)

    results = compute_layer_gradients_and_eval_with_noise(noise_level=0.0, **arguments)

    assert len(results) == 3
    assert results[2][0].shape == (2, 3, 16, 16)
    assert_equal(results, compute_layer_gradients_and_eval(**arguments))


def test_noise_is_added_to_the_layer_output_in_proportion_to_its_range(arguments):
    _, (clean,) = compute_layer_gradients_and_eval_with_noise(noise_level=0.0, **arguments)

    _, (noisy,) = compute_layer_gradients_and_eval_with_noise(
        noise_level=0.5, noise_fn=torch.ones_like, **arguments
    )

    value_range = clean.amax((1, 2, 3), keepdim=True) - clean.amin((1, 2, 3), keepdim=True)
    assert torch.allclose(noisy, clean + 0.5 * value_range)
