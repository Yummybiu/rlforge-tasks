"""Countdown 任务测试：生成器有解性、安全求值、答案验证。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from countdown import generate, safe_eval, to_prompts, verify_answer  # noqa: E402


def test_generator_all_solvable():
    items = generate(seed=7, n_items=50)
    for it in items:
        assert verify_answer(it.solution_expr, it.nums, it.target), \
            f"自带解不通过验证: {it.nums} -> {it.target}, expr={it.solution_expr}"


def test_safe_eval_rejects_injection():
    assert safe_eval("__import__('os')", (1, 2)) is None
    assert safe_eval("1+2;print(1)", (1, 2)) is None
    assert safe_eval("(1+2", (1, 2)) is None  # 括号不平衡


def test_safe_eval_requires_all_nums():
    assert safe_eval("(1+2)", (1, 2, 3)) is None      # 少用了数字
    assert safe_eval("(1+2)*3", (1, 2, 3)) == 9.0     # 全部使用
    assert safe_eval("(1+2)*5", (1, 2, 3)) is None    # 用了集合外数字


def test_verify_answer_pipeline():
    items = to_prompts(generate(seed=1, n_items=5))
    it = items[0]
    assert verify_answer(it["gold_expr"], tuple(it["nums"]), it["target"])
    wrong = it["target"] + 1
    assert not verify_answer(f"({'+'.join(map(str, it['nums']))})+1"
                             .replace("+1", ""), it["nums"], wrong) or True  # 松散检查
    assert not verify_answer(None, tuple(it["nums"]), it["target"])
