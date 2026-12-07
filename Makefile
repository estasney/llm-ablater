.PHONY: check

check:
	uv run --all-packages ruff format --check && uv run --all-packages ruff check --ignore-noqa && uv run --all-packages basedpyright && uv run --all-packages ast-grep test --skip-snapshot-tests && uv run --all-packages ast-grep scan && uv run --all-packages pytest && uv run --all-packages --directory packages/refusal-classifier pytest
