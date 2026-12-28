## Change

Describe the user-visible behavior and why it belongs in the provider-neutral
core.

## Statistical contract

- Sampling unit and weighting:
- Fitting, adoption, and audit separation:
- Descriptive, asymptotic, or finite-sample status:
- Paper result or derivation:

## Privacy and security

- [ ] No credentials, private rows, prompt IDs, host paths, provider settings,
      cloud identifiers, or hardware details are committed or written to
      aggregate artifacts.
- [ ] No executable model/config format or implicit network behavior is added.
- [ ] New dependencies and file-writing behavior have been reviewed.

## Validation

- [ ] `ruff check .`
- [ ] `ruff format --check .`
- [ ] `mypy src/radar`
- [ ] `pytest --cov=radar --cov-report=term-missing`
- [ ] `python scripts/check_release.py`
- [ ] `python -m build && python -m twine check dist/*`

List exact results and any remaining limitation.
