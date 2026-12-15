# pytest-stochastic

A pytest plugin for principled stochastic testing. Users declare properties of their
test statistic (bounds, variance, sub-Gaussian parameter) via a decorator, and the
framework automatically selects the tightest concentration inequality, computes the
worst-case sample size for the target error budgets (`failure_prob` for false
failures, `miss_prob` for false passes), and runs the test with early stopping:
anytime-valid evidence (`sequential.py`) is updated after every sample and the test
stops as soon as its verdict is certified. Includes an offline tune mode
(`--stochastic-tune`) that profiles tests and persists discovered parameters to
`.stochastic.toml`.

Statistical validity is the product: every e-process factor must satisfy
`E[exp(g)] <= 1` under its null (checked exactly in `tests/test_sequential.py`), and
end-to-end error rates are checked by seeded simulation in
`tests/test_calibration.py`. Keep both in step with any change to the bounds, the
estimators or the stopping rule.

## Development

- **Package manager:** [uv](https://docs.astral.sh/uv/)
- **Formatting/linting:** [ruff](https://docs.astral.sh/ruff/)
- **Type checking:** [ty](https://docs.astral.sh/ty/)

## Commands

```sh
uv run pytest              # run tests
uv run ruff check .        # lint
uv run ruff format .       # format
uv run ty check            # type check
uv run mkdocs serve        # serve docs locally (http://127.0.0.1:8000)
uv run mkdocs build        # build static docs site to site/
uv run pytest examples     # run the documentation's worked examples
uv run python benchmarks/sample_counts.py   # samples used vs. classical fixed n
```

## Documentation

Docs live in `docs/` and are built with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/).
Install docs dependencies with `uv sync --group docs`. The navigation structure is
defined in `mkdocs.yml`. API reference pages use
[mkdocstrings](https://mkdocstrings.github.io/) to auto-generate from docstrings.

Write the docs in the voice of the author's writeup at
https://ddimmery.com/posts/pytest-stochastic/, without copying it: plain, direct,
second person, short. Say where the tool does not help (expensive samples). Keep
the home page and `README.md` brief and let the guides carry the detail, explaining
each thing once and linking to it from elsewhere. Avoid feature lists with bold
lead-ins, marketing claims, and boilerplate sections ("Best practices", "Next
steps", "Checklist"). Keep every number reproducible from the code, and use
sentence case for headings and nav labels.

The site's look follows ddimmery.com: tokens and layout in
`docs/stylesheets/extra.css`, fonts self-hosted in `docs/assets/fonts/`, MathJax 4
with Neo-Euler configured in `docs/javascripts/mathjax.js`.
