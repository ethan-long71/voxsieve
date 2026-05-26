#!/usr/bin/env bash
# 打一个发布 tag：更新版本号后运行 `scripts/release.sh 0.3.0`。
# 只负责校验与打 tag，实际发布交给 release.yml 工作流。
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "用法: scripts/release.sh <version>   例如 scripts/release.sh 0.3.0" >&2
  exit 1
fi

VERSION="$1"
TAG="v${VERSION}"

# 校验 pyproject 里的版本与传入一致，避免打错 tag
FILE_VERSION=$(grep -E '^version = ' pyproject.toml | head -1 | sed -E 's/version = "(.*)"/\1/')
if [ "$FILE_VERSION" != "$VERSION" ]; then
  echo "版本不一致: pyproject=$FILE_VERSION, 传入=$VERSION" >&2
  echo "请先更新 pyproject.toml 与 src/voxsieve/__init__.py 的版本号" >&2
  exit 1
fi

echo "为 $TAG 打 tag ..."
git tag -a "$TAG" -m "Release $TAG"
echo "已创建 tag $TAG，推送：git push origin $TAG"
