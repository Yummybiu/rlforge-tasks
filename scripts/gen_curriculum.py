"""GSM8K 课程学习难度分桶（RLForge 数据资产 / 任务三）。

难度度量（全部可从数据程序化提取，不依赖人工标注）：
    steps  = answer 中 "<<" 计算链标注的个数（推理步骤数代理）
    digits = "####" 最终答案的十进制位数（数值规模代理）

三档分桶规则（先判 hard，再判 easy，其余为 medium）：
    hard   : steps >= 5 或 digits >= 5
    easy   : steps <= 2 且 digits <= 3
    medium : 其余

id 约定：gsm8k_train_{行号:05d}，与 gsm8k_variants.py 的 source_id 一致，
可直接被 smoke_trl.load_gsm8k_prompts 的行号索引交叉引用。
解析失败（无 #### / 答案非整数）的行不硬造，计入 unparsed_ids 并如实报告。

用法:
    python scripts/gen_curriculum.py
产出:
    assets/curriculum.json   {meta, stages, buckets:{easy,medium,hard}/{ids,...}}
本地无 cache/gsm8k/main/train-*.parquet 时输出空骨架 + 文档说明。
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GSM8K_PARQUET = ROOT / "cache" / "gsm8k" / "main" / "train-00000-of-00001.parquet"
OUT_PATH = ROOT / "assets" / "curriculum.json"

FINAL_RE = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")

BUCKET_RULES = {
    "easy": "steps <= 2 and digits <= 3",
    "medium": "not easy and not hard",
    "hard": "steps >= 5 or digits >= 5",
}


def parse_metrics(answer: str):
    """返回 (steps, digits)；无法解析返回 None（诚实跳过，不硬造）。"""
    m = FINAL_RE.search(answer)
    if not m:
        return None
    final = m.group(1).replace(",", "").rstrip(".")
    if "." in final:
        final = final.split(".")[0].lstrip("-")
    digits = len(final.lstrip("-"))
    steps = answer.count("<<")
    return steps, digits


def bucket_of(steps: int, digits: int) -> str:
    if steps >= 5 or digits >= 5:
        return "hard"
    if steps <= 2 and digits <= 3:
        return "easy"
    return "medium"


def _empty_skeleton(note: str) -> dict:
    return {
        "meta": {
            "task": "gsm8k_curriculum",
            "status": "skipped_no_local_data",
            "note": note,
            "expected_source": str(GSM8K_PARQUET),
            "bucket_rules": BUCKET_RULES,
            "difficulty_metrics": {
                "steps": "answer 中 '<<expr=val>>' 计算链标注个数",
                "digits": "'####' 最终答案的十进制位数",
            },
            "usage": "补齐 parquet 后重跑 scripts/gen_curriculum.py 即得完整分桶",
        },
        "stages": [],
        "buckets": {"easy": {"ids": []}, "medium": {"ids": []}, "hard": {"ids": []}},
    }


def main():
    if not GSM8K_PARQUET.exists():
        out = _empty_skeleton(
            "未找到本地 GSM8K train parquet，输出空骨架；"
            "放置 cache/gsm8k/main/train-00000-of-00001.parquet 后重跑。")
        OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"[skip] {out['meta']['note']}")
        return

    try:
        import pandas as pd
        rows = pd.read_parquet(GSM8K_PARQUET, columns=["answer"])
    except ImportError:
        import pyarrow.parquet as pq
        rows = pq.read_table(GSM8K_PARQUET, columns=["answer"]).to_pandas()

    buckets = {"easy": [], "medium": [], "hard": []}
    unparsed = []
    hist = {"easy": {"steps": {}, "digits": {}}, "medium": {"steps": {}, "digits": {}},
            "hard": {"steps": {}, "digits": {}}}
    for i, ans in enumerate(rows["answer"]):
        pid = f"gsm8k_train_{i:05d}"
        m = parse_metrics(str(ans))
        if m is None:
            unparsed.append(pid)
            continue
        steps, digits = m
        b = bucket_of(steps, digits)
        buckets[b].append(pid)
        hist[b]["steps"][steps] = hist[b]["steps"].get(steps, 0) + 1
        hist[b]["digits"][digits] = hist[b]["digits"].get(digits, 0) + 1

    n_total = len(rows)
    stats = {b: {"n": len(v),
                 "steps_hist": dict(sorted(hist[b]["steps"].items())),
                 "digits_hist": dict(sorted(hist[b]["digits"].items()))}
             for b, v in buckets.items()}
    out = {
        "meta": {
            "task": "gsm8k_curriculum",
            "source": str(GSM8K_PARQUET.relative_to(ROOT)),
            "n_total": n_total,
            "bucket_rules": BUCKET_RULES,
            "difficulty_metrics": {
                "steps": "answer 中 '<<expr=val>>' 计算链标注个数（推理步骤数代理）",
                "digits": "'####' 最终答案的十进制位数（数值规模代理）",
            },
            "bucket_stats": stats,
            "n_unparsed": len(unparsed),
            "unparsed_ids": unparsed,
            "honesty_note": "无 #### 标注的行计入 unparsed，不硬造归属",
        },
        # 课程学习建议训练顺序：easy → medium → hard
        "stages": [
            {"order": 1, "bucket": "easy", "n": stats["easy"]["n"],
             "policy": "热身：短计算链、小数值，建立 <think>/<answer> 格式与正确性"},
            {"order": 2, "bucket": "medium", "n": stats["medium"]["n"],
             "policy": "主训练：中等步骤数/数值，逐步提升多步推理"},
            {"order": 3, "bucket": "hard", "n": stats["hard"]["n"],
             "policy": "进阶：长计算链/大数值，配合更长 max_completion_length"},
        ],
        "buckets": {b: {"ids": ids} for b, ids in buckets.items()},
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[done] {n_total} rows → {OUT_PATH}")
    for b in ("easy", "medium", "hard"):
        print(f"  - {b}: {stats[b]['n']} ({stats[b]['n'] / n_total:.1%})")
    print(f"  - unparsed: {len(unparsed)}")


if __name__ == "__main__":
    main()
