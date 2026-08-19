# Developer Guidelines

Before committing to code review, please make sure
- Tests run
- There are no linting and formatting issues from ruff
- No more pyright errors are introduced (currently at 1290, see [pyright](###pyright)below)

## Running tests, linting and formatting

### With UV
```bash
uv run pytest
uv run ruff check
uv run ruff format
```

### From within conda or Python venv
```bash
pytest
ruff check
ruff format
```

### pyright

pyright was introduced late in the project and all errors are not yet fixed because of that.

To help developers the current count is in [pyright-status.txt](../pyright-status.txt), we urge developers to fix these as we go along so we can get to 0 over time.

To update the count run `uv run pyright | tail -1 > pyright-status.txt` in project root and **make sure that you are lowering the count**!

To check the count, run `uv run pyright` and compare output with [pyright-status.txt](../pyright-status.txt)

Please make a habit of updating [pyright-status.txt](../pyright-status.txt) in each branch/MR.
