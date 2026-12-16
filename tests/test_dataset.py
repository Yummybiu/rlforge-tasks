"""Check the published, deterministic task set without a model or a dataset download."""
from collections import Counter
import json
from pathlib import Path

from scripts.countdown import verify_answer


def test_generated_tasks():
    data = json.loads((Path(__file__).parents[1] / "assets/countdown_600.json").read_text(encoding="utf8"))
    items = data["items"]
    assert len(items) == len({q["id"] for q in items}) == 600
    assert Counter(q["difficulty"] for q in items) == {"easy": 200, "medium": 200, "hard": 200}
    for q in items:
        assert verify_answer(q["solution_expr"], tuple(q["nums"]), q["target"]), q["id"]


def test_numbers_are_not_concatenated_across_spaces():
    assert not verify_answer("1 2+3", (12, 3), 15)
    assert verify_answer("12 + 3", (12, 3), 15)


def test_duplicate_numbers_and_zero_division():
    assert verify_answer("(3 + 3) * 2", (3, 3, 2), 12)
    assert not verify_answer("3 * 2", (3, 3, 2), 6)
    assert not verify_answer("2/(3-3)", (3, 3, 2), 0)
