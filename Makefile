PY ?= python3
export PYTHONPATH := src

.PHONY: demo sweep meta onnx test all clean

demo:
	$(PY) scripts/run_demo.py

sweep:
	$(PY) scripts/sensitivity.py

meta:
	$(PY) scripts/run_meta.py

onnx:
	$(PY) scripts/export_onnx.py

test:
	$(PY) -m pytest tests -q

all: test demo sweep meta onnx

clean:
	rm -rf results/figures results/report.md results/metrics.json \
	       results/sensitivity.md results/sensitivity.csv \
	       results/meta.md results/meta.json results/model_spec.md results/model_spec.json \
	       models
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	find . -name .pytest_cache -type d -prune -exec rm -rf {} +
