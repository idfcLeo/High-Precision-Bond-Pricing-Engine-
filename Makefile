.PHONY: run test bench report docker-build docker-run clean

PYTHON ?= python

run:
	PYTHONPATH=src $(PYTHON) -m bond_engine.cli run-all

test:
	PYTHONPATH=src $(PYTHON) -m pytest tests/

bench:
	PYTHONPATH=src $(PYTHON) -m bond_engine.cli benchmark

report:
	PYTHONPATH=src $(PYTHON) -m bond_engine.cli run-all --output-dir artifacts

docker-build:
	docker build -t yubi-bond-engine:latest .

docker-run: docker-build
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" yubi-bond-engine:latest

clean:
	rm -rf artifacts .pytest_cache src/*.egg-info build dist
