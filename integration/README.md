# Dashboard Integration Package

This directory is the framework-neutral handoff for the separate dashboard developer. It contains no frontend code and no HTTP endpoint definitions.

- [`documentation/DASHBOARD_INTEGRATION_GUIDE.md`](documentation/DASHBOARD_INTEGRATION_GUIDE.md) gives the operation-by-operation workflow and Python examples.
- [`documentation/BACKEND_FRONTEND_CONTRACT.md`](documentation/BACKEND_FRONTEND_CONTRACT.md) defines fields, types, null behavior, statuses, errors and interpretation limits.
- [`documentation/backend_functions.json`](documentation/backend_functions.json) is the checked function/signature index.
- [`schemas/README.md`](schemas/README.md) lists the machine-readable schemas.
- `examples/` contains anonymous synthetic example response envelopes.
- `tests/test_integration.py` validates schemas, function signatures, examples, errors and backend independence.

Run integration validation from the project root with `python -m unittest discover -s integration/tests -v`.
