# Tests

The tests are organised in three levels. Each level has its own directory and a
pytest marker of the same name.

| Level | Directory | What a test covers | Typical question |
|---|---|---|---|
| Unit | `tests/unit` | One function or class in isolation, with hand-computed expected values | Does `SumPos` pool the way its formula says? |
| Integration | `tests/integration` | Several pnpxai components working together on a small model | Does every explainer return a map of the input's shape and leave the model untouched? |
| Feature | `tests/feature` | A documented user workflow from start to finish | Does `AutoExplanationForImageClassification` recommend, explain, evaluate and optimize as the README shows? |

The directories `tests/detector`, `tests/evaluator` and `tests/explainers` hold
older tests. They are kept as they are and are not part of the three levels.

## Running

```bash
pip install pytest

pytest tests/unit tests/integration tests/feature   # the three levels
pytest -m unit                                      # one level
pytest -m "integration or feature"
pytest tests                                        # everything, including the older tests
```

The three levels need no network, no GPU and no pretrained weights. They run
with a fixed seed and take about half a minute on CPU. The older tests
download pretrained models.

To measure coverage:

```bash
pip install coverage
coverage run --branch --source=pnpxai -m pytest tests
coverage report
```

## How the tests are built

**Small models with known answers.** `tests/toy_models.py` defines the models
and data used throughout: a small CNN, a linear classifier, a tiny vision
transformer, and time-series, text and visual-question-answering models. Where
possible a test compares against a value that follows from theory, not against
a stored output:

- on a linear model, Gradient equals the weight row of the target class and
  Gradient x Input equals weight times input;
- Integrated Gradients sums to the difference between the output for the
  input and the output for the baseline;
- LRP on a bias-free ReLU network conserves the relevance it starts from;
- KernelSHAP on a linear model returns the Shapley value of each segment,
  which is the sum of the contributions of its pixels.

**Workflows as users write them.** Feature tests follow the README and the
tutorials: the calls, the argument names and the order are the documented ones.

**No stored outputs.** No test compares against a file of saved numbers, so a
change of library version does not require regenerating fixtures.

## Known defects

When a test uncovers a defect that is not fixed in the same change, keep the
test, let it assert the correct behaviour, not the current one, and mark it

```python
@pytest.mark.xfail(strict=True, raises=<the error seen today>, reason="Known defect: ...")
```

Such a test is reported as `xfailed` and does not fail the run. Because the
mark is strict, the test fails as soon as the defect is fixed; remove the mark
in the same change, and the test then guards the fix.

List the known defects with their reasons:

```bash
pytest tests/unit tests/integration tests/feature -rx
```

## Adding a test

1. Choose the level by what the test needs: one object (unit), several
   components (integration), or a whole documented workflow (feature).
2. Put the file in that directory. Give it a name that is unique across all
   test directories; they are not packages, so two files with the same name
   would collide.
3. Reuse the models and data builders in `tests/toy_models.py`, and prefer an
   expected value that can be derived by hand.
4. A new explainer should be added to the lists in
   `tests/integration/test_explainer_contract.py`, so that it is held to the
   same contract as the existing ones.

`tests/conftest.py` adds the level markers from the directory names, seeds
`random`, NumPy and PyTorch before every test of the three levels, and hides a
few routine Captum and SciPy warnings so that warnings from pnpxai itself stay
visible.
