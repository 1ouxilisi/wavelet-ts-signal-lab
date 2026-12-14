PY ?= python3
export PYTHONPATH := src

.PHONY: demo sweep test all clean

demo:
	$(PY) scripts/run_demo.py

sweep:
	$(PY) scripts/sensitivity.py

test:
	$(PY) -m pytest tests -q

all: test demo sweep

clean:
	rm -rf results/figures results/report.md results/metrics.json \
	       results/sensitivity.md results/sensitivity.csv
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find . -name .pytest_cache -type d -prune -exec rm -rf {} +
