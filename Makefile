.PHONY: up down test eval logs

COMPOSE ?= docker compose
PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

test:
	$(PYTEST) backend/tests -v

eval:
	$(COMPOSE) exec backend python -m app.eval --update-readme
