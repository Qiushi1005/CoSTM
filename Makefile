PYTHON ?= python3

.PHONY: check test figures model-catalog

check:
	PYTHON=$(PYTHON) ./scripts/smoke_test.sh

test:
	$(PYTHON) -m unittest discover -s tests -p 'test_*.py'

figures:
	PYTHON=$(PYTHON) ./scripts/reproduce_figures.sh results/figures

model-catalog:
	$(PYTHON) tools/report_models.py --include-parameters --output docs/model_catalog.json
