"""生成 Countdown RLVR 任务集 600 题（三难度分桶），全量自检后落盘 JSON。

分桶（每桶 200 题）：
    easy   : 3 个数字, 目标 10-100
    medium : 4 个数字, 目标 10-500
    hard   : 5 个数字, 目标 10-1000

验证纪律：每题 solution_expr 必须通过 countdown.verify_answer
（safe_eval 白名单求值 + 用数多重集校验 + 目标比对）。不过验证的题不入库；
落盘前再做一次全量自检，失败题剔除并补生成，保证 pass_rate == 100%。

用法:
    python scripts/gen_countdown_600.py
产出:
    assets/countdown_600.json   {meta, items:[{id, nums, target, difficulty,
                                 solution_expr, prompt}]}
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from countdown import PROMPT_TMPL, verify_answer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "assets" / "countdown_600.json"

SEED = 20260905
N_PER_BUCKET = 200
MAX_NUM = 20  # 数字取值 [1, 20]，与 countdown.generate 默认一致
BUCKETS = {
    "easy": {"n_nums": 3, "target_range": (10, 100)},
    "medium": {"n_nums": 4, "target_range": (10, 500)},
    "hard": {"n_nums": 5, "target_range": (10, 1000)},
}
MAX_ATTEMPTS_PER_ITEM = 5000


def _construct(rng: random.Random, n_nums: int):
    """构造式生成：先随机数字与左折叠算式，目标取算式值——保证必有解。

    除法仅在整除时保留（与 float 求值精确一致），中间值全为整数。
    """
    nums = tuple(rng.randint(1, MAX_NUM) for _ in range(n_nums))
    order = list(nums)
    rng.shuffle(order)
    expr, val = str(order[0]), order[0]
    for x in order[1:]:
        op = rng.choice("+-*/")
        if op == "/" and (x == 0 or val % x != 0):
            op = rng.choice("+-*")
        expr = f"({expr}{op}{x})"
        val = {"+": val + x, "-": val - x, "*": val * x,
               "/": val // x if x else val}[op]
    return nums, expr, int(val)


def gen_bucket(difficulty: str, cfg: dict, rng: random.Random, seen: set):
    """生成一个难度桶：只收录通过 verify_answer 的题，返回 (items, stats)。"""
    n_nums, (lo, hi) = cfg["n_nums"], cfg["target_range"]
    items, attempts, dropped_unverified, dropped_dup = [], 0, 0, 0
    while len(items) < N_PER_BUCKET:
        attempts += 1
        if attempts > N_PER_BUCKET * MAX_ATTEMPTS_PER_ITEM:
            raise RuntimeError(f"[{difficulty}] 生成失败：尝试次数超限")
        nums, expr, val = _construct(rng, n_nums)
        if not (lo <= val <= hi):
            continue
        key = (nums, val)
        if key in seen:
            dropped_dup += 1
            continue
        # ---- 验证纪律：白名单求值 + 用数校验 + 目标校验，不过不入库 ----
        if not verify_answer(expr, nums, val):
            dropped_unverified += 1
            continue
        seen.add(key)
        items.append({
            "id": f"countdown_{difficulty}_{len(items):03d}",
            "nums": list(nums),
            "target": val,
            "difficulty": difficulty,
            "solution_expr": expr,
            "prompt": PROMPT_TMPL.format(nums=list(nums), target=val),
        })
    stats = {"n_items": len(items), "n_nums": n_nums, "target_range": [lo, hi],
             "attempts": attempts, "dropped_unverified": dropped_unverified,
             "dropped_duplicate": dropped_dup}
    return items, stats


def full_selfcheck(items: list) -> tuple[set, int]:
    """全量自检：逐题重跑 verify_answer + 字段一致性。返回 (失败 id, 通过数)。"""
    bad = set()
    for it in items:
        diff = it["difficulty"]
        n_nums = BUCKETS[diff]["n_nums"]
        lo, hi = BUCKETS[diff]["target_range"]
        ok = (
            verify_answer(it["solution_expr"], tuple(it["nums"]), it["target"])
            and it["prompt"] == PROMPT_TMPL.format(nums=it["nums"], target=it["target"])
            and len(it["nums"]) == n_nums
            and lo <= it["target"] <= hi
        )
        if not ok:
            bad.add(it["id"])
    return bad, len(items) - len(bad)


def main():
    rng = random.Random(SEED)
    seen, all_items, bucket_stats = set(), [], {}
    for diff, cfg in BUCKETS.items():
        items, stats = gen_bucket(diff, cfg, rng, seen)
        all_items.extend(items)
        bucket_stats[diff] = stats
        print(f"[gen] {diff}: {stats['n_items']} 题 "
              f"(attempts={stats['attempts']}, "
              f"dropped_unverified={stats['dropped_unverified']}, "
              f"dropped_duplicate={stats['dropped_duplicate']})")

    # ---- 落盘前全量自检，任何不过验证的题剔除并补生成 ----
    bad, passed = full_selfcheck(all_items)
    if bad:
        print(f"[selfcheck] 发现 {len(bad)} 题不过验证，剔除补生成: {sorted(bad)}")
        by_diff = {}
        for it in all_items:
            by_diff.setdefault(it["difficulty"], []).append(it)
        all_items = [it for it in all_items if it["id"] not in bad]
        for diff in {it["id"].split("_")[1] for it in all_items} | \
                    {i.split("_")[1] for i in bad}:
            need = N_PER_BUCKET - sum(1 for it in all_items
                                      if it["difficulty"] == diff)
            for it in all_items:
                if it["difficulty"] == diff:
                    seen.discard((tuple(it["nums"]), it["target"]))
            while need > 0:
                nums, expr, val = _construct(rng, BUCKETS[diff]["n_nums"])
                lo, hi = BUCKETS[diff]["target_range"]
                if not (lo <= val <= hi) or (nums, val) in seen:
                    continue
                if not verify_answer(expr, nums, val):
                    continue
                seen.add((nums, val))
                all_items.append({
                    "id": f"countdown_{diff}_"
                          f"{sum(1 for x in all_items if x['difficulty'] == diff):03d}",
                    "nums": list(nums), "target": val, "difficulty": diff,
                    "solution_expr": expr,
                    "prompt": PROMPT_TMPL.format(nums=list(nums), target=val),
                })
                need -= 1
        bad, passed = full_selfcheck(all_items)
    assert not bad, f"自检仍有失败题: {bad}"

    n_total = len(all_items)
    meta = {
        "task": "countdown_rlvR_600",
        "generator": "scripts/gen_countdown_600.py (复用 scripts/countdown.py 的 "
                     "PROMPT_TMPL / verify_answer)",
        "seed": SEED,
        "n_total": n_total,
        "bucket_stats": bucket_stats,
        "verification": {
            "pass_rate": round(passed / n_total, 4) if n_total else 0.0,
            "checker": "countdown.verify_answer = safe_eval 白名单求值 "
                       "+ 用数多重集校验(全部数字各用一次) + 目标比对",
            "policy": "不过验证的题在生成期剔除；落盘前再全量自检一遍",
        },
        "nums_range": [1, MAX_NUM],
    }
    assert meta["verification"]["pass_rate"] == 1.0

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps({"meta": meta, "items": all_items}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"[done] {n_total} 题 → {OUT_PATH} (pass_rate="
          f"{meta['verification']['pass_rate']:.0%})")
    for diff, st in bucket_stats.items():
        n = sum(1 for it in all_items if it["difficulty"] == diff)
        print(f"  - {diff}: {n} 题, n_nums={st['n_nums']}, "
              f"target∈{st['target_range']}")


if __name__ == "__main__":
    main()
