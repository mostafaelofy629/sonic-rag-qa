from __future__ import annotations

import json
import csv
from pathlib import Path
from dotenv import load_dotenv

from sonic.config import Settings
from sonic.pipeline import build_or_load_index, ask


def contains_any(text: str, phrases: list[str]) -> bool:
    t = (text or "").lower()
    return any((p or "").lower() in t for p in phrases)


def evidence_hit(retrieved: list[dict], hints: list[dict]) -> bool:
    if not hints:
        return False
    for h in hints:
        hs = (h.get("source") or "").lower()
        hp = h.get("page")
        for r in retrieved:
            rs = (r.get("source") or "").lower()
            rp = r.get("page")
            if hs and hs == rs and (hp is None or hp == rp):
                return True
    return False


def main():
    load_dotenv()
    settings = Settings()

    eval_path = Path("eval/eval_set.json")
    items = json.loads(eval_path.read_text(encoding="utf-8"))

    vs = build_or_load_index(settings, rebuild=False)

    out_rows = []
    for item in items:
        qid = item.get("id")
        q = item["question"]
        expected = item.get("expected_contains", [])
        hints = item.get("evidence_hint", [])

        result = ask(vs, q, settings)
        ans = result["answer"]
        retrieved = result["retrieved"]

        out_rows.append({
            "id": qid,
            "question": q,
            "abstained": result["abstained"],
            "answer_contains_expected": contains_any(ans, expected) if expected else "",
            "retrieval_hit_evidence_hint": evidence_hit(retrieved, hints) if hints else "",
            "answer": ans.replace("\n", " "),
        })

    out_csv = Path("eval/results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_rows[0].keys())
        w.writeheader()
        w.writerows(out_rows)

    print(f"Wrote {out_csv.resolve()}")


if __name__ == "__main__":
    main()
