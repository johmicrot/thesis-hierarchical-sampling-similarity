# Makefile for Image Similarity with HBS

VENV := .venv
PY := python3

.PHONY: setup run train eval clean freeze

setup:
	@echo "🚀 Creating virtual environment and installing dependencies..."
	$(PY) -m venv $(VENV)
	. $(VENV)/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
	@echo "✅ Environment ready. Activate it with: source $(VENV)/bin/activate"

run:
	. $(VENV)/bin/activate && $(PY) quick_smoke2.py

train:
	. $(VENV)/bin/activate && $(PY) -m src.train --arch fe_cs_ps --sampling L3 --epochs 5

eval:
	. $(VENV)/bin/activate && $(PY) -m src.evaluate

freeze:
	. $(VENV)/bin/activate && pip freeze > requirements_lock.txt && echo "🔒 Wrote requirements_lock.txt"

clean:
	rm -rf $(VENV) checkpoints results __pycache__ **/__pycache__

train-semi:
	. $(VENV)/bin/activate && $(PY) -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining semi-hard

train-old-hard:
	. $(VENV)/bin/activate && $(PY) -m src.train --arch fe_cs_ps --sampling L3 --epochs 5 --mining old-hard
