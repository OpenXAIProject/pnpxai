EVALUATION_METRIC_AUTO_KWARGS = {}

EVALUATION_METRIC_REVERSE_SORT = {
    "MuFidelity": True,
    "AbPC": True,
    "LeRF": True,
    "MoRF": False,
    "Complexity": False,
    "Sensitivity": False
}

EVALUATION_METRIC_SORT_PRIORITY = [
    "MuFidelity",
    "Sensitivity",
    "Complexity"
]