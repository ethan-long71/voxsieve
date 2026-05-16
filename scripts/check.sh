#!/usr/bin/env bash
# 本地一键跑全部检查：lint + 格式 + 类型 + 测试（带覆盖率）。
set -euo pipefail

echo "==> ruff"
ruff check .

echo "==> black"
black --check .

echo "==> mypy"
mypy

echo "==> pytest"
pytest --cov=voxsieve --cov-report=term-missing

echo "全部检查通过 ✓"
