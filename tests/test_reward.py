"""reward 函数单元测试（离线，无 GPU）。"""

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from smoke_trl import extract_answer, normalize_number, make_reward_fn  # noqa: E402


def test_eval_help_without_training_dependencies():
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_math.py"
    result = subprocess.run(
        [sys.executable, "-S", "-X", "utf8", str(script), "--help"],
        check=True, capture_output=True, encoding="utf-8",
    )
    assert "--model" in result.stdout and "--out" in result.stdout
    assert "pass@1" in result.stdout


def test_normalize_number():
    assert normalize_number("1,234") == "1234"
    assert normalize_number("$45.") == "45"
    assert normalize_number("The answer is 72 km/h") == "72"  # 取最后一个数字
    assert normalize_number("no number here") is None
    assert normalize_number(None) is None


def test_extract_answer():
    assert extract_answer("<think>x</think><answer>42</answer>") == "42"
    assert extract_answer("no tags") is None
    assert extract_answer("<answer> 3.5 </answer>") == "3.5"


def test_reward_components():
    fn = make_reward_fn()
    golds = ["42", "42", "42", "42"]
    comps = [
        "<think>reasoning</think><answer>42</answer>",   # 满分 1.3
        "<answer>42</answer>",                            # 答对无思考 1.2
        "<think>reasoning</think><answer>99</answer>",    # 有格式答错 0.3
        "garbage no tags",                                 # 0
    ]
    r = fn(completions=comps, gold=golds)
    assert abs(r[0] - 1.3) < 1e-6
    assert abs(r[1] - 1.2) < 1e-6
    assert abs(r[2] - 0.3) < 1e-6
    assert r[3] == 0.0


def test_reward_comma_format_still_correct():
    fn = make_reward_fn()
    r = fn(completions=["<answer>1,234</answer>"], gold=["1234"])
    assert r[0] >= 1.0, "带逗号的正确数字应计为答对"
