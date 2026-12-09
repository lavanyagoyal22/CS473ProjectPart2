"""Approach 2 demo: INFERENCE ONLY (loads saved weights, no training).
Run:  python demo_approach2.py
"""
import approach2

CASES = [
    ("Example 1 (real training pair, instructor grade 80)",
     'SELECT DISTINCT "order_dow", count("order_number") AS "order_count" FROM "order" '
     'GROUP BY "order_dow" HAVING order_count > 12000',
     'SELECT DISTINCT "order_dow", count("order_number") AS "order_count" FROM "order" '
     'GROUP BY "order_dow"', 80),
    ("Example 2 (real training pair, instructor grade 70)",
     "SELECT order_id FROM `order-product` GROUP BY order_id ORDER BY order_id;",
     "SELECT order_id FROM `order-product` GROUP BY order_id HAVING count(*) >= 3 ORDER BY order_id;", 70),
    ("Example 3 (made-up: one-character fix that matters)",
     "SELECT user_id FROM \"order\" GROUP BY user_id HAVING COUNT(order_id) > 10",
     "SELECT user_id FROM \"order\" GROUP BY user_id HAVING COUNT(order_id) >= 10", None),
]

model = approach2.load_model("weights", {}, {})
print("Model loaded from weights/approach2.joblib (no training).\n")
for title, q, r, grade in CASES:
    info = model.explain(q, r)
    print("=" * 70)
    print(title)
    print("  student query :", q)
    print("  repaired query:", r)
    for e in info["edits"]:
        print(f"  edit          : {e['op']} '{e['from'] or e['to']}'")
    print(f"  edit distance : {info['distance']} tokens  (original query = {info['len_q']} tokens)")
    print(f"  normalized    : {info['normalised']:.2f}")
    print(f"  predicted     : {info['score']:.1f}" + (f"    instructor grade: {grade}" if grade else ""))
