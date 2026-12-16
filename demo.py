"""Generate and verify one puzzle, then test a numerically correct but invalid answer."""
from scripts.countdown import generate, verify_answer

if __name__ == "__main__":
    item = generate(seed=42, n_items=1)[0]
    print(f"用 {item.nums} 凑出 {item.target}，每个数字用一次。")
    for expr in (item.solution_expr, f"({item.solution_expr})+0"):
        ok = verify_answer(expr, item.nums, item.target)
        print(f"{expr}  {'通过' if ok else '未通过'}")
    print("第二个算式的结果相同，但多用了一个 0。")
