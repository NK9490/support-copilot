"""Retrieval evaluation: how often does the correct section appear in the top 3?"""
import rag

TESTS = [
    ("Can I return an opened item?", "Return window"),
    ("Can I send back a gift card?", "Non-returnable items"),
    ("How do I start a return?", "How to start a return"),
    ("When will my refund arrive?", "Refund timing"),
    ("How long does standard delivery take?", "Delivery times"),
    ("Is shipping free on a 60 dollar order?", "Free shipping"),
    ("My tracking link has not updated", "Tracking your order"),
    ("Do you ship to Australia?", "International orders"),
    ("Does the warranty cover water damage?", "What is not covered"),
    ("Can I buy extended warranty next month?", "Extended warranty"),
]  # add 5 more of your own to reach 15

hits = 0
for question, expected in TESTS:
    results = rag.get_retriever().search(question, 3)
    found = any(r["section"] == expected for r in results)
    hits += found
    print(("PASS" if found else "FAIL"), "|", question, "->", [r["section"] for r in results])

print(f"\nHit rate @3: {hits}/{len(TESTS)} = {hits / len(TESTS):.0%}")
