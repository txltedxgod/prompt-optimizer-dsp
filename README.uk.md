# prompt-optimizer-dsp

[English](README.md) · [Українська](README.uk.md)

Детермінований компілятор і евристичний оцінювач промптів (підказки заземлення, критерії структури, few-shot форматування, оцінка token F1 та валідація JSON) на **FastAPI**.

---

## Швидкий старт

```bash
pip install -r requirements.txt
uvicorn dspy_opt.api:app --reload --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
```

## Тестування та лінтинг

```bash
pip install -r requirements.txt pytest ruff httpx
ruff check .
pytest -v tests/
```

## Ліцензія

[MIT](LICENSE)
