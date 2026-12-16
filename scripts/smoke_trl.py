"""用 TRL 和 LoRA 在 GSM8K 子集上跑一次 GRPO 训练。

默认从 cache/models/ 加载 Qwen2.5-0.5B-Instruct，使用 2048 道训练题。

示例
    python scripts/smoke_trl.py --max-steps 200 --prompts 2048

产出：
    outputs/rlforge_smoke/          LoRA adapter
    outputs/rlforge_smoke/metrics.json   逐步 reward/长度/熵曲线数据
    outputs/rlforge_smoke/curves.png     reward 曲线图
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # instruct 起步：格式遵循更好教
LOCAL_MODELS = Path(__file__).resolve().parents[1] / "cache" / "models"
GSM8K_LOCAL = Path(__file__).resolve().parents[1] / "cache" / "gsm8k"

THINK_RE = re.compile(r"<think>.*?</think>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)


# ------------------------------------------------------------------ reward
def extract_answer(text: str) -> str | None:
    m = ANSWER_RE.search(text)
    return m.group(1).strip() if m else None


def normalize_number(s: str) -> str | None:
    """GSM8K 答案归一化：去逗号/空格/$，取最后一个数字串。"""
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    return nums[-1] if nums else None


def make_reward_fn():
    """可验证奖励：格式分 + 正确性分。返回 reward_fn(prompts, completions, **kw)。

    按以下规则累计分数。
      +0.2 出现合法 <answer> 标签；+0.1 出现 <think> 段；
      +1.0 数值答案与 gold 一致（归一化后字符串比较，支持逗号/单位噪声）。
    """
    def reward_fn(prompts=None, completions=None, **kwargs):
        golds = kwargs.get("gold")
        rewards = []
        for i, comp in enumerate(completions):
            text = comp if isinstance(comp, str) else comp[0]["content"]
            r = 0.0
            if ANSWER_RE.search(text):
                r += 0.2
            if THINK_RE.search(text):
                r += 0.1
            gold = golds[i] if golds else None
            if normalize_number(extract_answer(text)) is not None and \
               normalize_number(gold) is not None and \
               normalize_number(extract_answer(text)) == normalize_number(gold):
                r += 1.0
            rewards.append(r)
        return rewards
    return reward_fn


# ------------------------------------------------------------------ data
def load_gsm8k_prompts(n_prompts: int):
    """GSM8K train 子集。本地 parquet 优先（cache/gsm8k/），否则在线。"""
    from datasets import load_dataset
    local = GSM8K_LOCAL / "main"
    if (local / "train-00000-of-00001.parquet").exists():
        ds = load_dataset("parquet",
                          data_files={"train": str(local / "train-00000-of-00001.parquet")},
                          split="train")
    else:
        ds = load_dataset("openai/gsm8k", "main", split="train")
    ds = ds.shuffle(seed=42).select(range(min(n_prompts, len(ds))))
    def fmt(ex):
        prompt = (
            "Solve the math problem. Reason step by step inside <think> tags, "
            "then give the final number inside <answer> tags.\n\n"
            f"Question: {ex['question']}"
        )
        return {"prompt": prompt, "gold": ex["answer"].split("####")[-1].strip()}
    return ds.map(fmt)


# ------------------------------------------------------------------ train
def main():
    ap = argparse.ArgumentParser(description="用 GSM8K 的格式分和答案分训练 LoRA 适配器（GRPO）。")
    ap.add_argument("--model", default=str(LOCAL_MODELS / "Qwen2.5-0.5B-Instruct"),
                    help="模型名或目录，默认 cache/models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--max-steps", type=int, default=200,
                    help="训练步数上限（默认 200）")
    ap.add_argument("--prompts", type=int, default=2048,
                    help="打乱训练集后抽取的题数（默认 2048）")
    ap.add_argument("--batch", type=int, default=8,
                    help="每张卡的批大小（默认 8）")
    ap.add_argument("--accum", type=int, default=2,
                    help="梯度累积步数（默认 2）")
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="学习率（默认 0.0001）")
    ap.add_argument("--lora-r", type=int, default=16,
                    help="LoRA 的秩（默认 16）")
    ap.add_argument("--out", default="outputs/rlforge_smoke",
                    help="保存适配器和训练日志的目录（默认 %(default)s）")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset  # noqa: F401 (预热 import 路径)
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_ds = load_gsm8k_prompts(args.prompts)
    print(f"[data] {len(train_ds)} prompts loaded")

    cfg = GRPOConfig(
        output_dir=str(out),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        num_generations=8,             # 组大小 G
        max_prompt_length=512,
        max_completion_length=256,
        learning_rate=args.lr,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        bf16=torch.cuda.is_available(),
        use_vllm=False,                # 冒烟用 HF generate，避免装 vLLM
    )
    trainer = GRPOTrainer(
        model=model,
        args=cfg,
        train_dataset=train_ds,
        reward_funcs=make_reward_fn(),
        peft_config=LoraConfig(r=args.lora_r, lora_alpha=32, lora_dropout=0.05,
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    )
    trainer.train()

    trainer.save_model(str(out))
    # 导出指标
    history = trainer.state.log_history
    metrics = [
        {k: v for k, v in h.items() if k in (
            "step", "reward", "rewards/reward_fn/mean", "completions/mean_length",
            "entropy", "loss", "kl")}
        for h in history if "step" in h
    ]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[done] {len(metrics)} 条日志 → {out/'metrics.json'}")

    # 画 reward 曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        steps = [m["step"] for m in metrics]
        rkeys = [k for k in ("reward", "rewards/reward_fn/mean") if k in metrics[0]]
        if rkeys:
            plt.figure(figsize=(7, 4))
            plt.plot(steps, [m[rkeys[0]] for m in metrics], marker=".", ms=3)
            plt.xlabel("step"); plt.ylabel("mean reward")
            plt.title(f"RLForge smoke GRPO ({args.max_steps} steps, LoRA r={args.lora_r})")
            plt.grid(alpha=0.3); plt.tight_layout()
            plt.savefig(out / "curves.png", dpi=150)
            print(f"[plot] {out/'curves.png'}")
    except Exception as e:
        print(f"[plot skipped] {e}")


if __name__ == "__main__":
    main()
