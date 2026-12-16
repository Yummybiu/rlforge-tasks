# RLForge Tasks

[![tests](https://github.com/Yummybiu/rlforge-tasks/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/rlforge-tasks/actions/workflows/tests.yml)

这里收了两类数学推理任务。Countdown 给出一组数字，检查模型能不能按规则凑出目标值。GSM8K 用题解里的中间算式改写题目，再重新计算答案。

## Countdown

每道题给出一组数字和一个目标值。可以用加减乘除和括号，每个数字都要用，出现几次就用几次。

```python
from scripts.countdown import verify_answer

nums = (3, 3, 2)
assert verify_answer("(3 + 3) * 2", nums, 12)
assert not verify_answer("(3 + 3) * 2 + 0", nums, 12)
```

第二个算式也等于 12，但多用了一个 0。[验证器](scripts/countdown.py)先逐个核对数字和出现次数，再用递归下降解析器计算结果，与目标值的误差要小于 `1e-6`。

在仓库根目录运行 `python demo.py` 就能试一题。这个例子只用到 Python 3.10+ 的标准库。

[样题文件](assets/countdown_600.json)里有 600 道题，分别用 3、4、5 个数字，每组 200 道。[生成器](scripts/gen_countdown_600.py)先随机拼出一个合法算式，再取它的值作为目标。重新生成会用固定种子覆盖这份 JSON，并逐题检查参考解。

```bash
python scripts/gen_countdown_600.py
```

## GSM8K

[gsm8k_variants.py](scripts/gsm8k_variants.py)支持替换题目里的数值，以及交换已知条件和待求量。先跑内置样例，无需下载训练集。

```bash
python scripts/gsm8k_variants.py --selftest
```

处理自己的数据时，安装 `pandas` 和 `pyarrow`，把 GSM8K 的训练文件放在 `cache/gsm8k/main/train-00000-of-00001.parquet`。可以先取前 20 行看看改写结果。

```bash
python scripts/gsm8k_variants.py --limit 20
```

生成的题目保存在 `assets/gsm8k_variants.jsonl`。如果输出条数和输入不同，可以打开 `assets/gsm8k_variants_report.json` 看跳过原因。例如题目中的 `24` 恰好也是上一步算出的 `3 × 8`，脚本就无法判断下一步引用的是哪一个，会把这道题记为 `ambiguous_literal`。

## 训练和测试

[难度分桶](scripts/gen_curriculum.py)、[GRPO 训练](scripts/smoke_trl.py)和[评测](scripts/eval_math.py)可以分开跑。训练时，输出包含成对的 `<answer>` 标签得 0.2 分，包含 `<think>` 段得 0.1 分。提取出的答案和参考答案归一化后一致，再加 1 分。评测时的 `pass@1` 只统计答案是否匹配。

模型和训练数据需要另备。训练依赖 PyTorch、Transformers、TRL、PEFT 和 Datasets。只看参数或跑单元测试时用不到这些包。

```bash
python scripts/eval_math.py --help
python -m pip install pytest
python -m pytest -q tests
```
