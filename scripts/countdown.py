"""Countdown 数字游戏任务生成器（RLForge 阶段 1 第二任务）。

规则：给定目标数和 一组正整数，用 + - * / 将数字各用一次（可只用子集的
经典变体这里固定为全部用上），凑出目标。答案可程序化验证——典型的
可验证奖励（RLVR）任务，TinyZero 同款。

产出 prompt 要求模型输出 <think> 推理 + <answer> 完整算式（如 "(3+5)*2-9"），
奖励端用表达式求值验证（安全白名单解析，不用 eval）。
"""

import re
import random
from dataclasses import dataclass

PROMPT_TMPL = (
    "Use each of the numbers {nums} exactly once with + - * / (and parentheses) "
    "to reach the target {target}. Think inside <think> tags, then give ONLY the "
    "final expression inside <answer> tags, e.g. <answer>(3+5)*2-9</answer>."
)


@dataclass
class CountdownItem:
    nums: tuple
    target: int
    solution_expr: str


# ---------------------------------------------------------------- 求值
def safe_eval(expr: str, allowed_nums: tuple) -> float | None:
    """白名单校验 + 求值：只允许数字/运算符/括号，数字必须是给定数字的多重集。"""
    if not isinstance(expr, str) or len(expr) > 256 or re.search(r"\d\s+\d", expr):
        return None
    cleaned = expr.replace(" ", "")
    if not cleaned or len(cleaned) > 64:
        return None
    if not re.fullmatch(r"[0-9+\-*/()]+", cleaned):
        return None
    used = tuple(int(t) for t in re.findall(r"\d+", cleaned))
    pool = list(allowed_nums)
    for u in used:
        if u in pool:
            pool.remove(u)
        else:
            return None
    if pool:  # 必须用完全部数字
        return None
    try:
        return float(_safe_calc(cleaned))
    except Exception:
        return None


def _safe_calc(expr: str) -> float:
    """极简递归下降求值（+ - * / 与括号），避免 eval 的任意代码执行。"""
    pos = [0]

    def peek():
        return expr[pos[0]] if pos[0] < len(expr) else None

    def parse_expr():  # + -
        v = parse_term()
        while peek() in ("+", "-"):
            op = expr[pos[0]]
            pos[0] += 1
            rhs = parse_term()
            v = v + rhs if op == "+" else v - rhs
        return v

    def parse_term():  # * /
        v = parse_factor()
        while peek() in ("*", "/"):
            op = expr[pos[0]]
            pos[0] += 1
            rhs = parse_factor()
            if op == "*":
                v = v * rhs
            else:
                if abs(rhs) < 1e-9:
                    raise ZeroDivisionError
                v = v / rhs
        return v

    def parse_factor():
        c = peek()
        if c == "(":
            pos[0] += 1
            v = parse_expr()
            if peek() != ")":
                raise ValueError("unbalanced")
            pos[0] += 1
            return v
        if c == "-":
            pos[0] += 1
            return -parse_factor()
        start = pos[0]
        while peek() is not None and (peek().isdigit()):
            pos[0] += 1
        if start == pos[0]:
            raise ValueError("no number")
        return float(expr[start:pos[0]])

    v = parse_expr()
    if pos[0] != len(expr):
        raise ValueError("trailing")
    return v


# ---------------------------------------------------------------- 生成
def generate(seed: int = 42, n_items: int = 1000, n_nums: int = 4,
             max_num: int = 20) -> list:
    """生成必有解的 Countdown 任务（构造式：先随机算式，再取其值当目标）。"""
    rng = random.Random(seed)
    items = []
    while len(items) < n_items:
        nums = tuple(rng.randint(1, max_num) for _ in range(n_nums))
        # 构造式保证有解：随机组合前 n-1 个数的结果与最后一个数运算
        order = list(nums)
        rng.shuffle(order)
        expr = str(order[0])
        val = order[0]
        for x in order[1:]:
            op = rng.choice("+-*/")
            if op == "/" and (x == 0 or val % x != 0):
                op = rng.choice("+-*")
            expr = f"({expr}{op}{x})"
            val = {"+": val + x, "-": val - x, "*": val * x, "/": val // x if x else val}[op]
        if not (1 <= val <= 1000):
            continue
        items.append(CountdownItem(nums=nums, target=int(val), solution_expr=expr))
    return items


def to_prompts(items: list) -> list:
    return [{"prompt": PROMPT_TMPL.format(nums=list(it.nums), target=it.target),
             "gold_expr": it.solution_expr, "target": it.target,
             "nums": list(it.nums)} for it in items]




def verify_answer(answer_expr: str, nums: tuple, target: int) -> bool:
    """模型答案验证：白名单求值 + 用数校验 + 目标比对。"""
    if answer_expr is None:
        return False
    v = safe_eval(answer_expr, tuple(nums))
    return v is not None and abs(v - target) < 1e-6
