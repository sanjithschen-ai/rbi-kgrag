# RBI Compliance KG-RAG Platform — developer workflows
# Usage: make <target>

COMPOSE := docker compose

.PHONY: help build up down logs ps migrate seed reprocess check test lint clean

help:
	@echo "Targets:"
	@echo "  build      Build all images (backend/worker/beat/flower)"
	@echo "  up         Start the full stack in the background"
	@echo "  down       Stop the stack (volumes preserved)"
	@echo "  logs       Tail backend + worker logs"
	@echo "  ps         Show container status"
	@echo "  migrate    Run Alembic migrations inside the backend container"
	@echo "  seed       Seed the 22 RBI regulation categories"
	@echo "  ingest     Register + queue every PDF in raw_pdfs/rbi_master_directions"
	@echo "  reprocess  Queue all pending/failed documents for ingestion"
	@echo "  check      Print datastore counts (Postgres/Qdrant/Neo4j/Redis)"
	@echo "  test       Run the unit test suite locally"
	@echo "  lint       Run ruff lint checks"
	@echo "  clean      Stop stack AND delete all data volumes (destructive)"

build:
	$(COMPOSE) build

up:
	$(COMPOSE) up -d
	@echo "API docs:  http://localhost:8000/docs"
	@echo "Flower:    http://localhost:5555"
	@echo "Neo4j:     http://localhost:7474"
	@echo "Grafana:   http://localhost:3001 (admin/admin)"

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f backend worker

ps:
	$(COMPOSE) ps

migrate:
	$(COMPOSE) exec backend alembic upgrade head

seed:
	python scripts/seed_regulations.py

ingest:
	python scripts/ingest_folder.py

reprocess:
	python scripts/reprocess_all.py --all

communities:
	python scripts/build_communities.py

check:
	python scripts/check_databases.py

test:
	python -m pytest

lint:
	python -m ruff check app scripts tests

clean:
	$(COMPOSE) down -v