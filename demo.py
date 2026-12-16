"""Generate and verify one puzzle, then test a numerically correct but invalid answer."""
from scripts.countdown import generate, verify_answer

if __name__ == "__main__":
    item = generate(seed=42, n_items=1)[0]
    print(f"Use {item.nums} once each to reach {item.target}")
    for expr in (item.solution_expr, f"({item.solution_expr})+0"):
        print(f"{expr} -> {verify_answer(expr, item.nums, item.target)}")
