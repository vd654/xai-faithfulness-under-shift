.PHONY: setup test smoke full analyze-smoke analyze-full clean-results

setup:
	uv sync --python 3.12 --extra dev

test:
	.venv/bin/pytest

smoke:
	.venv/bin/python -m xai_shift.cli --config configs/smoke.yaml

full:
	.venv/bin/python -m xai_shift.cli --config configs/full.yaml

analyze-smoke:
	.venv/bin/python -m xai_shift.cli --config configs/smoke.yaml --analyze-only

analyze-full:
	.venv/bin/python -m xai_shift.cli --config configs/full.yaml --analyze-only

clean-results:
	@echo "Results are evidence artifacts; remove them explicitly if regeneration is intended."

