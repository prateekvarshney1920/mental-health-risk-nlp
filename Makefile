# Shortcuts (macOS / Linux). VENV defaults to .venv; override: make test VENV=~/.venvs/mhrnlp
VENV ?= .venv
PY := $(VENV)/bin/python

.PHONY: setup setup-bert test api app app-api

setup:        ## environment + tests (SVM only)
	MHRNLP_VENV=$(VENV) scripts/setup.sh

setup-bert:   ## also the optional BERT extra
	MHRNLP_VENV=$(VENV) scripts/setup.sh --with-bert

test:
	$(PY) -m pytest tests/ -q

api:          ## backend API on http://127.0.0.1:8000 (docs at /docs)
	$(PY) -m uvicorn src.api:app --host 127.0.0.1 --port 8000

app:          ## dashboard, scoring in-process
	$(PY) -m streamlit run app/streamlit_app.py

app-api:      ## dashboard that only displays; run `make api` first
	MHRNLP_API_URL=http://127.0.0.1:8000 $(PY) -m streamlit run app/streamlit_app.py
