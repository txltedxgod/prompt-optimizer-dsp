# prompt-optimizer-dsp

[English](README.md) · [Українська](README.uk.md)

[![CI](https://github.com/txltedxgod/prompt-optimizer-dsp/actions/workflows/ci.yml/badge.svg)](https://github.com/txltedxgod/prompt-optimizer-dsp/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-3DA639.svg)

Deterministic multi-candidate prompt compiler and heuristic evaluator (grounding cues, structure rubrics, few-shot formatting, token F1 / JSON validation) exposed via **FastAPI**.

## Highlights

- **Focused Python codebase** — structured around `.ruff_cache/ (0.17.5, CACHEDIR.TAG)`.
- **Automated verification** — includes local checks and GitHub Actions CI.
- **HTTP API** — exposes `3` documented route(s) including `GET /health`.

---

## Architecture

```mermaid
flowchart LR
    CLI[Client / HTTP] --> API[FastAPI / App Entrypoint]
    API --> SVC[Core Logic & Storage]
```

## Project layout

```text
.ruff_cache/ (0.17.5, CACHEDIR.TAG)
CONTRIBUTING.md
Dockerfile
Makefile
SECURITY.md
docker-compose.yml
dspy_opt/ (__init__.py, api.py, optimizer.py)
pyproject.toml
requirements.txt
tests/ (test_opt.py)
```

## Quick start

```bash
pip install -r requirements.txt
uvicorn dspy_opt.api:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## API endpoints

- `GET /health`
- `POST /api/v1/optimize`
- `POST /api/v1/evaluate`

## Testing

```bash
ruff check .
pytest -v tests/
```

## License

[MIT](LICENSE)
