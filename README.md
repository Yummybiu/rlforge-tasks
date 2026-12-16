# RLForge Tasks

[![tests](https://github.com/Yummybiu/rlforge-tasks/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/rlforge-tasks/actions/workflows/tests.yml) · [题目样本](assets/countdown_600.json) · [表达式验证器](scripts/countdown.py) · [测试](tests/)

**答案算对了，是否就该给奖励？** 用 3、3、2 凑出 12 时，`(3+3)*2` 满足要求，`(3+3)*2+0` 虽然结果相同，却额外使用了 0。这个工具箱分别检查算式能否解析、每个数字是否恰好使用一次，以及结果是否命中目标。

## 运行示例

使用 Python 3.10 或更高版本。以下命令只需要标准库，无需模型或外部数据。

```bash
git clone https://github.com/Yummybiu/rlforge-tasks.git
cd rlforge-tasks
python demo.py
python scripts/gen_countdown_600.py
python scripts/gsm8k_variants.py --selftest
```

生成器固定随机种子，先构造表达式再取目标值，并在写入前逐题复验。验证器采用递归下降解析，拒绝额外数字、除零和非法字符。数值比较容差为 1e-6。

| 生成组 | 数字个数 | 目标范围 | 题量 |
|---|---:|---:|---:|
| Easy | 3 | 10–100 | 200 |
| Medium | 4 | 10–500 | 200 |
| Hard | 5 | 10–1,000 | 200 |

分组描述生成参数。600 道题的参考解都能通过验证，模型在这些题上的正确率需要另行评测。

## 训练前的检查

```bash
python -m pip install pytest
python -m pytest -q tests
```

- [题目自检](tests/test_dataset.py)核对题目 ID、分组数量、参考解和数字重复使用。
- [GSM8K 变体生成](scripts/gsm8k_variants.py)与[难度分桶](scripts/gen_curriculum.py)读取用户自行准备的训练集。仓库仅附自生成的 Countdown 数据。
- [奖励函数](scripts/smoke_trl.py)把答案格式和数值匹配分开计分。[评测脚本](scripts/eval_math.py)可用于后续实验。训练脚本需要另配 PyTorch、TRL、Transformers、PEFT、Datasets 与模型权重，本仓库没有报告训练收益。

## English overview

Generate arithmetic tasks with known solutions and validate expressions against both the target and the input multiset. The offline demo, 600 generated tasks and test suite run without model weights.
