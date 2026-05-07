# Developer Guidelines

Before committing to code review, please make sure
- Tests run
- There are no linting and formatting issues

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
fuff format
```
