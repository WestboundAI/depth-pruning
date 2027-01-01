# Contributing

You can help by reporting problems, by adding a model that does not work yet, or by adding an importance method.

## Issues

Open an [issue](https://github.com/WestboundAI/depth-pruning/issues) to report a bug, request support for a model or suggest an improvement. For a bug or unexpected result, include the following details.

- the checkpoint and the input shapes
- the versions of Python, PyTorch and the model's library
- the scorers, and the data they were calibrated on
- the full error message, or the group and the task metric that look wrong

Report a security problem in private instead: [through GitHub](https://github.com/WestboundAI/depth-pruning/security/advisories/new) or to contact@westboundai.org.

## Pull requests

1. For anything larger than a fix, open an issue first, so that the approach is settled before you write the code.
2. Fork the repository and make one branch for each change.
3. Add a test that fails without your change, and [run the tests](#tests).
4. Open the pull request against `main`. Say what changes and why.

[CI](.github/workflows/tests.yml) tests the core library, classifiers, YOLO and Transformers and builds the website on every pull request.

### Terms

By contributing, you license your work under the [Apache License 2.0](LICENSE), as the rest of the project, and confirm you have the right to do so.

Start a new file in `depth_pruning/` with the two license lines that the others have.

Do not copy code from other projects. An adapted file keeps its own license, and that license may not fit this one.

## Tests

Install the `dev` extra with the [extras for the models you use](https://depth-pruning.westboundai.org/get-started/installation/#with-the-examples), and run the tests from the repository root. A model family's tests skip when its extra is missing.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Repository layout

| Path | Contents |
|---|---|
| [depth_pruning/pruner.py](depth_pruning/pruner.py) | `DepthPruner`, the entry point |
| [depth_pruning/graph/](depth_pruning/graph/) | Tracing (`export/`), addition groups and policies (`addition/`), and graph rewrites (`rewrite/`) |
| [depth_pruning/pruning/](depth_pruning/pruning/) | Group kinds (`roots/`), width planning and units (`width/`), importance and unit scorers (`importance/`), calibration (`calibration/`), decisions, and rollback |
| [depth_pruning/custom/](depth_pruning/custom/) | Custom roots, the region they span, and the attention head unit and scorer, apart from the core, which never imports them |
| [depth_pruning/utils/](depth_pruning/utils/) | Module filters, parameter and MAC metrics, and helpers for running the example inputs |
| [examples/](examples/) | Classification, detection, language and speech examples share helpers in `common/`. Use `run_benchmarks.sh` for score comparisons and `llms/whole_branch_vs_parts.py` for the comparison of addition and transform groups |
| [docs/](docs/) | [Website guide](docs/README.md), pages in `src/content/docs/`, and benchmark figures and data in `public/benchmarks/` |
| [tests/](tests/) | Tests on small and synthetic models, with fixtures in `helpers/` and recorded rankings in `golden/` |
