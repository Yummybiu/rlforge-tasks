"""按 GSM8K 题解里的算式改写数值，或把一道题改为反求已知量。

如果不能从原题和中间结果还原计算过程，就跳过这道题并记录原因。

(a) 数字扰动版 numeric_perturb —— 等比例替换题目数字并重算答案：
    解析 answer 里的 <<expr=val>> 计算链，仅当满足全部条件才接受：
      1. 链条为纯 + - * 结构（无除法/乘方，避免分数与非整数）；
      2. 每个字面量可溯源到题目数字或前序计算结果，且无歧义
         （字面量同时是题目数字和前序结果 → 拒绝）；
      3. 用原数字逐链回代，每步与标注值、末步与 #### 答案完全一致；
      4. 计算结果值不与题目数字重叠（保证改写正文无歧义）。
    接受后按同一 ratio 等比例替换链条引用的题目数字，用链重算新答案，
    并重写题目正文、答案正文与 <<>> 标注，保持 CoT 数值自洽。

(b) 逆运算版 inverse_condition —— 由答案反推缺失条件的模板题：
    在 (a) 接受的链条上隐藏一个题目数字（正文替换为 ?）。链条只有 + - *，
    对隐藏元是线性/仿射函数，用两点探测 f(0), f(1) 解出 h，要求
    h == 被隐藏原值 且数值回代 f(h) == 原答案（非线性/不一致即放弃）。
    gold = 被隐藏的原数字，可用 make_reward_fn 数值归一化直接验证。

用法:
    python scripts/gsm8k_variants.py --selftest   # 只跑内置合成用例自测
    python scripts/gsm8k_variants.py              # 自测 + 全量跑本地 parquet

产出:
    assets/gsm8k_variants.jsonl          变体数据（question/answer/gold）
    assets/gsm8k_variants_report.json    统计 + 跳过原因计数 + 样例
本地无 cache/gsm8k/main/train-*.parquet 时输出跳过报告并正常退出。
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from countdown import _safe_calc  # noqa: E402  (复用白名单递归下降求值器)

ROOT = Path(__file__).resolve().parents[1]
GSM8K_PARQUET = ROOT / "cache" / "gsm8k" / "main" / "train-00000-of-00001.parquet"
OUT_JSONL = ROOT / "assets" / "gsm8k_variants.jsonl"
OUT_REPORT = ROOT / "assets" / "gsm8k_variants_report.json"

SEED = 20260905
RATIOS = [2, 3, 4, 5, 1.5, 1.25, 0.5, 0.75]  # 等比例替换候选（二进制精确浮点）
MAX_NEW_NUM = 100_000
MAX_NEW_ANSWER = 10_000_000

CHAIN_RE = re.compile(r"<<([^<>]+?)=([^<>]+?)>>")
# 题目/正文中的整数（支持 1,000 逗号分组；忽略小数、小数点相邻数字）
NUM_RE = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?![\d.])|(?<![\d.])\d+(?![\d.])")
EXPR_OK_RE = re.compile(r"^[\d+\-*().]+$")


class Skip(Exception):
    """该题不满足增强条件——诚实跳过，不硬造。"""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


# ------------------------------------------------------------------ 解析
def _find_numbers(text: str):
    """返回 [(start, end, value)]：文本中所有整数的 span 与数值。"""
    return [(m.start(), m.end(), int(m.group().replace(",", "")))
            for m in NUM_RE.finditer(text)]


def _as_num(x) -> int:
    """_safe_calc 返回 float；整数链条统一转 int，避免 '144.0+14' 无法解析。"""
    return int(round(x)) if abs(x - round(x)) < 1e-9 else x


def _step_expr_str(tags, qval: dict, step_vals: list) -> str:
    """把带 tag 的 token 链还原成表达式字符串（q/prev 代入给定数值）。"""
    parts = []
    for kind, ref in tags:
        if kind == "op":
            parts.append(ref)
        elif kind == "q":
            parts.append(str(qval[ref]))
        else:
            parts.append(str(_as_num(step_vals[ref])))
    return "".join(parts)


def parse_item(question: str, answer: str) -> dict:
    """解析 <<>> 计算链并做全部一致性检查；不满足即 raise Skip。"""
    if "####" not in answer:
        raise Skip("no_final_marker")
    final_raw = answer.split("####")[-1].strip().replace(",", "").replace("$", "")
    try:
        final = int(final_raw)
    except ValueError:
        raise Skip("final_not_integer")

    chain = CHAIN_RE.findall(answer)
    if not chain:
        raise Skip("no_chain_annotation")

    qnums = _find_numbers(question)
    if not qnums:
        raise Skip("no_question_numbers")
    qset = {v for _, _, v in qnums}

    steps, prev = [], {}  # prev: 计算结果值 -> 步索引（取最新）
    for expr_raw, val_raw in chain:
        expr = expr_raw.strip().replace(",", "")
        if "/" in expr:
            raise Skip("has_division")
        if not EXPR_OK_RE.match(expr):
            raise Skip("expr_charset_unsupported")
        try:
            val = int(val_raw.strip().replace(",", "").replace("$", ""))
        except ValueError:
            raise Skip("step_value_not_integer")
        toks = re.findall(r"\d+|[+\-*()]", expr)
        if "".join(toks) != re.sub(r"\s+", "", expr):
            raise Skip("expr_not_tokenizable")

        tags = []
        for t in toks:
            if t in "+-*()":
                tags.append(("op", t))
                continue
            v = int(t)
            if v in qset:
                if v in prev:  # 同时是题目数字与前序结果 → 歧义，拒绝
                    raise Skip("ambiguous_literal")
                tags.append(("q", v))
            elif v in prev:
                tags.append(("prev", prev[v]))
            else:
                raise Skip("untraceable_literal")

        # 原数回代：每步必须精确重算出标注值
        expr_str = _step_expr_str(tags, {v: v for v in qset},
                                  [s["value"] for s in steps])
        try:
            ev = _safe_calc(expr_str)
        except Exception:
            raise Skip("step_eval_error")
        if abs(ev - val) > 1e-9:
            raise Skip("chain_inconsistent")
        steps.append({"tags": tags, "value": val, "expr": expr})
        prev[val] = len(steps) - 1

    if not steps:
        raise Skip("empty_chain")
    # 结果值与题目数字重叠会让正文改写产生歧义 → 拒绝
    if any(s["value"] in qset for s in steps):
        raise Skip("step_value_overlaps_question")
    if steps[-1]["value"] != final:
        raise Skip("final_mismatch")

    used_q = []
    for s in steps:
        for kind, ref in s["tags"]:
            if kind == "q" and ref not in used_q:
                used_q.append(ref)
    if not used_q:
        raise Skip("chain_has_no_question_number")

    return {"final": final, "qnums": qnums, "qset": qset,
            "steps": steps, "used_q": used_q}


# ------------------------------------------------------------------ (a) 扰动
def _replace_values(text: str, spans, valmap: dict) -> str:
    """按 span 把数值替换成 valmap[v]；不在 map 里的数值原样保留。"""
    out, cur = [], 0
    for start, end, v in spans:
        out.append(text[cur:start])
        out.append(str(valmap[v]) if v in valmap else text[start:end])
        cur = end
    out.append(text[cur:])
    return "".join(out)


def _rewrite_answer(answer: str, parsed: dict, new_q: dict,
                    new_step_vals: list) -> str:
    """重写答案正文：prose 数字按值替换，<<>> 标注按新数值重建。"""
    old2new = {}
    for i, s in enumerate(parsed["steps"]):
        old, new = s["value"], int(round(new_step_vals[i]))
        if old in old2new and old2new[old] != new:
            raise Skip("prose_value_conflict")
        old2new[old] = new
    valmap = {**new_q, **old2new}  # 两键集合不相交（parse 已排除重叠/歧义）

    body = answer.split("####")[0].rstrip()
    pieces, cur = [], 0
    for si, m in enumerate(CHAIN_RE.finditer(body)):
        prose = body[cur:m.start()]
        pieces.append(_replace_values(prose, _find_numbers(prose), valmap))
        if si >= len(parsed["steps"]):  # 理论不可达：同一解析器同序
            raise Skip("expr_not_tokenizable")
        new_expr = _step_expr_str(parsed["steps"][si]["tags"], new_q,
                                  new_step_vals)
        pieces.append(f"<<{new_expr}={int(round(new_step_vals[si]))}>>")
        cur = m.end()
    tail = body[cur:]
    pieces.append(_replace_values(tail, _find_numbers(tail), valmap))
    return "".join(pieces) + f"\n#### {int(round(new_step_vals[-1]))}"


def perturb(parsed: dict, question: str, answer: str, rng: random.Random,
            force_ratio=None) -> dict:
    """等比例替换链条引用的题目数字，重算答案并重写文本。"""
    ratios = [force_ratio] if force_ratio is not None else RATIOS[:]
    if force_ratio is None:
        rng.shuffle(ratios)
    for r in ratios:
        new_q = {}
        for v in parsed["used_q"]:
            nv = v * r
            if nv != int(nv) or int(nv) <= 0 or int(nv) == v \
                    or int(nv) > MAX_NEW_NUM:
                new_q = None
                break
            new_q[v] = int(nv)
        if new_q is None:
            continue
        try:
            new_step_vals = []
            for s in parsed["steps"]:
                new_step_vals.append(_as_num(
                    _safe_calc(_step_expr_str(s["tags"], new_q, new_step_vals))))
            new_answer = _rewrite_answer(answer, parsed, new_q, new_step_vals)
        except Skip:
            raise
        except Exception:
            continue
        new_final = int(round(new_step_vals[-1]))
        if not (0 < new_final <= MAX_NEW_ANSWER) or new_final == parsed["final"]:
            continue
        new_question = _replace_values(
            question, parsed["qnums"], {v: new_q[v] for v in new_q})
        # 自验收：变体必须被同一解析器无歧义接受（新结果值不得与新题目数字
        # 重叠/产生歧义字面量），否则视为识别不准 → 换下一 ratio 或跳过
        try:
            reparsed = parse_item(new_question, new_answer)
        except Skip:
            continue
        if reparsed["final"] != new_final:
            continue
        return {"question": new_question, "answer": new_answer,
                "gold": str(new_final), "ratio": r}
    raise Skip("no_valid_ratio")


# ------------------------------------------------------------------ (b) 逆运算
def make_inverse(parsed: dict, question: str, rng: random.Random) -> dict:
    """隐藏一个题目数字为 ?，由原答案反推；gold = 缺失数字。"""
    candidates = parsed["used_q"][:]
    rng.shuffle(candidates)
    final = parsed["final"]
    for v in candidates:
        def f(h, _v=v):
            qmap = {u: _as_num(h if u == _v else u) for u in parsed["qset"]}
            svals = []
            for s in parsed["steps"]:
                svals.append(
                    _as_num(_safe_calc(_step_expr_str(s["tags"], qmap, svals))))
            return svals[-1]
        try:
            f0, f1 = f(0), f(1)
        except Exception:
            continue
        a = f1 - f0
        if a == 0:
            continue  # 该数字不影响答案 → 不可反推
        num = final - f0
        if num % a != 0:
            continue
        h = num // a
        if h != v:            # 反解值必须等于被隐藏的原值（路径一致）
            continue
        try:
            if abs(f(h) - final) > 1e-9:
                continue      # 数值回代验证（非线性防护）
        except Exception:
            continue
        if v <= 0:
            continue
        spans = [(s, e) for s, e, u in parsed["qnums"] if u == v]
        out, cur = [], 0
        for s, e in spans:
            out.append(question[cur:s])
            out.append("?")
            cur = e
        out.append(question[cur:])
        q_new = "".join(out) + (
            "\n\nOne number in the question above has been replaced with \"?\". "
            f"Given that the correct final answer to the problem is {final}, "
            "what is the missing number?")
        return {"question": q_new,
                "answer": f"The missing number is {v}.\n#### {v}",
                "gold": str(v)}
    raise Skip("no_hideable_number")


# ------------------------------------------------------------------ 自测
def selftest() -> None:
    """内置合成用例：验收/拒绝路径 + 扰动/逆运算数值正确性。"""
    q_ok = ("Tom has 3 baskets with 12 apples in each basket and a bag with "
            "7 apples. How many apples does Tom have in all?")
    a_ok = ("Each basket has 3*12 = <<3*12=36>>36 apples.\n"
            "Together, Tom has 36+7 = <<36+7=43>>43 apples.\n#### 43")
    p = parse_item(q_ok, a_ok)
    assert p["final"] == 43 and p["used_q"] == [3, 12, 7], p

    v = perturb(p, q_ok, a_ok, random.Random(0), force_ratio=2)
    assert "6 baskets with 24 apples" in v["question"], v["question"]
    assert "a bag with 14 apples" in v["question"], v["question"]
    assert v["gold"] == "158" and "#### 158" in v["answer"], v  # 6*24+14
    assert "144" in v["answer"] and "36" not in v["answer"].split("####")[0], v
    # 新变体自身必须能被同一解析器接受并回代一致
    p2 = parse_item(v["question"], v["answer"])
    assert p2["final"] == 158

    inv = make_inverse(p, q_ok, random.Random(0))
    assert "?" in inv["question"] and inv["gold"] in {"3", "12", "7"}, inv
    assert f"final answer to the problem is 43" in inv["question"]
    # 反推可验证：gold 代回必须还原原答案
    hidden = int(inv["gold"])
    q_restored = inv["question"].split("\n\n")[0].replace("?", str(hidden))
    p3 = parse_item(q_restored, a_ok)
    assert p3["final"] == 43

    # 下面每道题都应跳过，逐项检查原因。
    cases = [
        # 歧义字面量：24 既是题目数字又是前序计算结果
        ("A tray holds 8 muffins. Mia baked 3 trays and also has 24 loose "
         "muffins. How many muffins does Mia have?",
         "She baked 3*8 = <<3*8=24>>24 muffins.\nIn total she has 24+24 = "
         "<<24+24=48>>48 muffins.\n#### 48", "ambiguous_literal"),
        # 字面量不可溯源：9 不在题目中
        ("Ken has 5 pens.",
         "Ken buys 9 more. 5+9 = <<5+9=14>>14 pens.\n#### 14",
         "untraceable_literal"),
        # 除法 → 不在纯加减乘子集
        ("A rope is 10 meters long. It is cut into 2 equal pieces.",
         "Each piece is 10/2 = <<10/2=5>>5 meters.\n#### 5", "has_division"),
        # 计算链与 #### 答案不一致
        ("Tom has 3 baskets with 12 apples in each basket and a bag with "
         "7 apples. How many apples does Tom have in all?",
         "Each basket has 3*12 = <<3*12=36>>36 apples.\nTogether, Tom has "
         "36+7 = <<36+7=43>>43 apples.\n#### 99", "final_mismatch"),
        # 结果值与题目数字重叠（正文改写歧义）
        ("Each box has 3 toys. Mark packs 4 boxes and a shelf holds 12 toys. "
         "How many toys does Mark pack?",
         "Mark packs 4*3 = <<4*3=12>>12 toys.\n#### 12",
         "step_value_overlaps_question"),
        # 无 <<>> 标注 → 无法程序化重算
        ("Ken has 5 pens and buys 9 more.",
         "5+9 = 14 pens in total.\n#### 14", "no_chain_annotation"),
    ]
    for q, a, reason in cases:
        try:
            parse_item(q, a)
        except Skip as e:
            assert e.reason == reason, f"期望 {reason}, 实得 {e.reason}"
        else:
            raise AssertionError(f"{reason} 用例未被拒绝: {q[:30]}")
    print(f"[selftest] 数值替换和反推校验通过，{len(cases)} 个跳过原因符合预期。")


# ------------------------------------------------------------------ 主流程
def _load_parquet(path: Path):
    try:
        import pandas as pd
        return pd.read_parquet(path, columns=["question", "answer"])
    except ImportError:
        import pyarrow.parquet as pq
        t = pq.read_table(path, columns=["question", "answer"])
        return t.to_pandas()


def run(limit=None) -> dict:
    rng = random.Random(SEED)
    parse_skip, perturb_skip, inverse_skip = Counter(), Counter(), Counter()
    records, parsed_ok, perturb_ok, inverse_ok = [], 0, 0, 0
    rows = _load_parquet(GSM8K_PARQUET)
    if limit:
        rows = rows.head(limit)
    for i, row in enumerate(rows.itertuples(index=False)):
        q, a = row.question, row.answer
        try:
            parsed = parse_item(q, a)
        except Skip as e:
            parse_skip[e.reason] += 1
            continue
        parsed_ok += 1
        try:
            v = perturb(parsed, q, a, rng)
            records.append({
                "id": f"gsm8k_perturb_{len([r for r in records if r['variant'] == 'numeric_perturb']):05d}",
                "source_id": f"gsm8k_train_{i:05d}",
                "variant": "numeric_perturb", "ratio": v["ratio"],
                "question": v["question"], "answer": v["answer"],
                "gold": v["gold"]})
        except Skip as e:
            perturb_skip[e.reason] += 1
        else:
            perturb_ok += 1
        try:
            v = make_inverse(parsed, q, rng)
            records.append({
                "id": f"gsm8k_inverse_{len([r for r in records if r['variant'] == 'inverse_condition']):05d}",
                "source_id": f"gsm8k_train_{i:05d}",
                "variant": "inverse_condition", "ratio": None,
                "question": v["question"], "answer": v["answer"],
                "gold": v["gold"]})
        except Skip as e:
            inverse_skip[e.reason] += 1
        else:
            inverse_ok += 1

    report = {
        "seed": SEED,
        "source": str(GSM8K_PARQUET.relative_to(ROOT)),
        "total_rows": len(rows),
        "parsed_ok": parsed_ok,
        "parse_skips": dict(parse_skip.most_common()),
        "perturb_ok": perturb_ok,
        "perturb_skips": dict(perturb_skip.most_common()),
        "inverse_ok": inverse_ok,
        "inverse_skips": dict(inverse_skip.most_common()),
        "n_records": len(records),
        "honesty_note": "先用原题数字核对每一步算式，再计算改写后的答案。跳过的题目按原因计数。",
        "samples": {
            "numeric_perturb": [r for r in records
                                if r["variant"] == "numeric_perturb"][:2],
            "inverse_condition": [r for r in records
                                  if r["variant"] == "inverse_condition"][:2],
        },
    }
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                          encoding="utf-8")
    print(f"[run] rows={len(rows)} parsed_ok={parsed_ok} "
          f"perturb_ok={perturb_ok} inverse_ok={inverse_ok}")
    print(f"[run] parse_skips={dict(parse_skip.most_common())}")
    print(f"[run] perturb_skips={dict(perturb_skip.most_common())}")
    print(f"[run] inverse_skips={dict(inverse_skip.most_common())}")
    print(f"[done] {len(records)} variants → {OUT_JSONL}")
    print(f"[done] report → {OUT_REPORT}")
    return report


def main():
    ap = argparse.ArgumentParser(
        description="从本地 GSM8K 训练集生成数值替换题和反推题。",
        epilog=f"输入文件为 {GSM8K_PARQUET.relative_to(ROOT).as_posix()}，题目和统计报告写入 assets/。",
    )
    ap.add_argument("--selftest", action="store_true", help="只用内置样例检查计算过程，不读取训练集")
    ap.add_argument("--limit", type=int, default=None, help="读取前 N 道原题，默认处理整个训练集")
    ap.add_argument("--skip-selftest", action="store_true",
                    help="处理训练集前跳过内置样例")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if not GSM8K_PARQUET.exists():
        # 本地无数据：输出跳过报告，正常退出
        report = {"status": "skipped_no_local_data",
                  "expected": str(GSM8K_PARQUET),
                  "note": f"找不到 {GSM8K_PARQUET.relative_to(ROOT).as_posix()}。"
                          "请放入训练文件后重试，或用 --selftest 运行内置样例。"}
        OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
        OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        print(f"[skip] {report['note']}")
        return
    if not args.skip_selftest:
        selftest()
    run(limit=args.limit)


if __name__ == "__main__":
    main()
