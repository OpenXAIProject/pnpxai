"""Shared pytest configuration for the layered test suite.

Tests under ``tests/unit``, ``tests/integration`` and ``tests/feature`` are
marked with the name of their directory, so one level can be selected with
``pytest -m unit``. They run on CPU with a fixed seed and need no network.
The older tests in the other directories are left as they are.
"""

import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent

# Make ``tests.toy_models`` and ``tests.helpers`` importable however pytest is
# started, and test this checkout rather than an installed copy of pnpxai.
if str(TESTS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR.parent))

LEVELS = {
    "unit": "one function or class in isolation",
    "integration": "several pnpxai components working together",
    "feature": "a documented user workflow, end to end",
}

# Notices that Captum and SciPy print on ordinary use. They are silenced for
# the layered tests so that warnings raised by pnpxai itself stay visible.
ROUTINE_WARNINGS = (
    "ignore:Input Tensor \\d+ did not already require gradients:UserWarning",
    "ignore:Setting backward hooks on ReLU activations:UserWarning",
    "ignore:You are providing multiple inputs for Lime / Kernel SHAP:UserWarning",
    "ignore:Minimum element in feature mask is not 0:UserWarning",
    "ignore:Multiple layers provided:UserWarning",
    "ignore:An input array is constant",
    # The small CNN of the tests accepts one input size only. UCAG says so each
    # time it explains that model; TestUCAGCropSize checks the warning itself.
    "ignore:UCAG enlarges its crops to the input size:UserWarning",
)


def _level_of(path) -> str:
    try:
        return Path(str(path)).resolve().relative_to(TESTS_DIR).parts[0]
    except (ValueError, IndexError):
        return ""


def pytest_configure(config):
    for name, description in LEVELS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


def pytest_collection_modifyitems(items):
    for item in items:
        level = _level_of(item.path)
        if level in LEVELS:
            item.add_marker(getattr(pytest.mark, level))
            for routine_warning in ROUTINE_WARNINGS:
                item.add_marker(pytest.mark.filterwarnings(routine_warning))


@pytest.fixture(autouse=True)
def _fixed_seed(request):
    """Seed the layered tests. The older tests keep their own behaviour."""
    if _level_of(request.node.path) in LEVELS:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)


@pytest.fixture(scope="session", autouse=True)
def _quiet_optuna():
    """Keep one log line per optimization trial out of the test output."""
    import optuna

    previous = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    yield
    optuna.logging.set_verbosity(previous)
