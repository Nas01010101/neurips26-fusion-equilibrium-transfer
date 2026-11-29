# Contributing

Use Python 3.12 and uv.

```
make setup
uv run pytest -q
uv run ruff check src tests scripts
```

Do not add MAST equilibrium data or files derived from it. Do not add credentials, tokens or private Final inputs.

For a reproduction mismatch, open the reproduction issue template and include the Final number, operating system, Python and uv versions, command, the printed sha256 output, and the matching lines from `docs/SUBMITTED.sha256`. Do not attach private inputs or prediction files.
