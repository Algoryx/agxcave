# Developer Guidelines

Before committing to code review, please make sure
- Tests run
- There are no linting and formatting issues

## Running tests

### With UV
```bash
uv run pytest
```

### From within conda or Python venv
```bash
pytest
```

## Linting and formatting

### With UV
```bash
uv run ruff check
```

### From within conda or Python venv
```bash
ruff check
```
