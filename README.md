# RLForge Tasks

[![tests](https://github.com/Yummybiu/rlforge-tasks/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/rlforge-tasks/actions/workflows/tests.yml)

做数学推理实验时用到的几个脚本，主要用来生成 Countdown 题目、改写 GSM8K 训练样本和检查模型输出。

## Countdown

每道题给出一组数字和一个目标值。可以用加减乘除和括号，每个数字都要用，出现几次就用几次。

```python
from scripts.countdown import verify_answer

nums = (3, 3, 2)
assert verify_answer("(3 + 3) * 2", nums, 12)
assert not verify_answer("(3 + 3) * 2 + 0", nums, 12)
```

第二个算式也等于 12，但多用了一个 0。[验证器](scripts/countdown.py)自己解析表达式，检查用过的数字，再用 `1e-6` 的容差比较结果。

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

输出写到 `assets/gsm8k_variants.jsonl`，统计信息在 `assets/gsm8k_variants_report.json`。原始训练集和模型权重需要另外准备。

## 训练和测试

[难度分桶](scripts/gen_curriculum.py)、[奖励函数](scripts/smoke_trl.py)和[评测脚本](scripts/eval_math.py)可以分开用。奖励函数分别检查输出格式和数值答案。跑训练时需要另外安装 PyTorch、Transformers、TRL、PEFT 和 Datasets。

```bash
python -m pip install pytest
python -m pytest -q tests
```
