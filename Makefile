.PHONY: setup test verify smoke full analyze-smoke analyze-full clean-results

setup:
	uv sync --locked --python 3.12 --extra dev

test:
	PYTHONPATH=src .venv/bin/python -m pytest

verify:
	uv lock --check
	PYTHONPATH=src .venv/bin/python -m pytest
	PYTHONPATH=src .venv/bin/python -m xai_shift.cli --config configs/full.yaml --analyze-only

smoke:
	PYTHONPATH=src .venv/bin/python -m xai_shift.cli --config configs/smoke.yaml

full:
	PYTHONPATH=src .venv/bin/python -m xai_shift.cli --config configs/full.yaml

analyze-smoke:
	PYTHONPATH=src .venv/bin/python -m xai_shift.cli --config configs/smoke.yaml --analyze-only

analyze-full:
	PYTHONPATH=src .venv/bin/python -m xai_shift.cli --config configs/full.yaml --analyze-only

clean-results:
	@echo "Results are evidence artifacts; remove them explicitly if regeneration is intended."

