"""GSM8K 评测：pass@1 + 行为统计（响应长度 / 格式遵循率 / 反思词频）。

用法（示例）：
    python scripts/eval_math.py --model cache/models/Qwen2.5-0.5B-Instruct \
        --split test --n 500 --out outputs/eval_base.json

每题用贪心解码生成一次。pass@1 由归一化后的答案计算。
输出长度、<think> 标记和关键词次数单独统计，不参与判分。
"""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from smoke_trl import extract_answer, normalize_number  # noqa: E402

PROMPT_TMPL = (
    "Solve the math problem. Reason step by step inside <think> tags, "
    "then give the final number inside <answer> tags.\n\nQuestion: {q}"
)
REFLECTION_WORDS = ("wait", "actually", "re-check", "recheck", "let me verify", "hold on")


def load_split(n: int, split: str = "test"):
    from datasets import load_dataset
    local = Path(__file__).resolve().parents[1] / "cache" / "gsm8k" / "main"
    f = local / f"{split}-00000-of-00001.parquet"
    if f.exists():
        ds = load_dataset("parquet", data_files={split: str(f)}, split=split)
    else:
        ds = load_dataset("openai/gsm8k", "main", split=split)
    if n:
        ds = ds.select(range(min(n, len(ds))))
    return [(ex["question"], ex["answer"].split("####")[-1].strip()) for ex in ds]


def generate_answers(model, tokenizer, items, batch_size: int = 16,
                     max_new_tokens: int = 512):
    import torch

    device = next(model.parameters()).device
    outs = []
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        prompts = [PROMPT_TMPL.format(q=q) for q, _ in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True,
                        padding_side="left").to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        for j in range(len(chunk)):
            text = tokenizer.decode(gen[j][enc["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
            outs.append(text)
        print(f"\r[gen] {min(i + batch_size, len(items))}/{len(items)}", end="")
    print()
    return outs


def behavior_stats(completions: list) -> dict:
    lengths = [len(c.split()) for c in completions]
    think_rate = sum(1 for c in completions if "<think>" in c) / max(len(completions), 1)
    refl = sum(sum(c.lower().count(w) for w in REFLECTION_WORDS) for c in completions)
    return {
        "mean_length_words": round(sum(lengths) / max(len(lengths), 1), 1),
        "think_format_rate": round(think_rate, 4),
        "reflection_word_total": refl,
    }


def evaluate(model, tokenizer, n: int = 500, split: str = "test",
             batch_size: int = 16) -> dict:
    items = load_split(n, split)
    completions = generate_answers(model, tokenizer, items, batch_size)
    correct = 0
    for (q, gold), comp in zip(items, completions):
        if normalize_number(extract_answer(comp)) == normalize_number(gold) and \
                normalize_number(gold) is not None:
            correct += 1
    stats = {
        "task": "eval-gsm8k",
        "split": split,
        "n": len(items),
        "pass@1": round(correct / max(len(items), 1), 4),
        **behavior_stats(completions),
    }
    return stats


def main():
    ap = argparse.ArgumentParser(
        description="在 GSM8K 上逐题生成一次答案，计算 pass@1 并记录输出长度。",
        epilog="优先读取 cache/gsm8k/main/ 下的 Parquet 文件，找不到时由 Datasets 加载 openai/gsm8k。",
    )
    ap.add_argument("--model", required=True,
                    help="模型目录或 Hugging Face 模型名")
    ap.add_argument("--adapter", default=None, help="要加载的 LoRA 适配器目录（可选）")
    ap.add_argument("--split", default="test",
                    help="数据集划分（默认 test）")
    ap.add_argument("--n", type=int, default=500,
                    help="取前 N 道题，默认 500，设为 0 使用全部样本")
    ap.add_argument("--batch", type=int, default=16,
                    help="每批题数（默认 16）")
    ap.add_argument("--out", required=True,
                    help="保存评测结果的 JSON 文件")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    stats = evaluate(model, tok, n=args.n, split=args.split, batch_size=args.batch)
    stats["model"] = args.model
    stats["adapter"] = args.adapter
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
