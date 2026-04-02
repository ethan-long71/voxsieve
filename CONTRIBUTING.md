# 贡献指南

欢迎参与 VoxSieve！无论是修 bug、加功能，还是改进文档，都非常感谢。

## 开发环境

```bash
git clone https://github.com/ethan-long71/voxsieve.git
cd voxsieve
pip install -e ".[dev]"
pre-commit install
```

## 提交前自检

请确保以下四项全部通过（CI 也会跑同样的检查）：

```bash
ruff check .          # lint
black --check .       # 格式
mypy                  # 类型
pytest                # 测试
```

装了 `pre-commit` 后，`ruff` 与 `black` 会在每次 commit 时自动跑。

## 代码风格

- 行宽 100，`black` + `ruff` 统一格式；
- 公共函数要有 docstring（中文），类型标注尽量完整；
- 只在"为什么这么做"不显然时写注释，不解释"做了什么"；
- 数值代码请标注数组的形状与含义。

## 测试约定

- 新功能要带测试，测试文件与源码模块一一对应（`tests/test_<module>.py`）；
- 涉及随机性的地方用固定种子，保证可复现；
- 端到端行为（如"提取应改善 SI-SDR"）用合成数据断言，不依赖外部文件。

## 提交信息

不强制某种格式，但推荐用简洁的祈使句，必要时补一两行动机说明。小步提交、
一次只做一件事，会让 review 更轻松。

## 报告问题

用 issue 模板，尽量给出最小可复现代码与环境信息。音频相关问题请附上采样率、
时长、大致 SNR / 重叠情况。
