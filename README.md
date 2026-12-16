# prompt-optimizer-dsp

[English](README.md) · [Українська](README.uk.md)

Deterministic multi-candidate prompt compiler and heuristic evaluator (grounding cues, structure rubrics, few-shot formatting, token F1 / JSON validation) exposed via **FastAPI**.

---

## Quick Start

```bash
pip install -r requirements.txt
uvicorn dspy_opt.api:app --reload --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Testing & Linting

```bash
pip install -r requirements.txt pytest ruff httpx
ruff check .
pytest -v tests/
```

## License

[MIT](LICENSE)
