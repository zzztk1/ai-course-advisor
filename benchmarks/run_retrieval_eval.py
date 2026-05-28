import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.rag import RAGService


def main() -> None:
    cases_path = PROJECT_ROOT / "eval" / "retrieval_eval_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8-sig"))
    service = RAGService()

    results = []
    hit_count = 0

    for case in cases:
        documents, kb_hit, filters = service.retrieve(case["query"])
        combined_text = "\n".join(item["content"] for item in documents)
        keyword_hit = all(keyword in combined_text for keyword in case["expected_keywords"])
        hit_count += 1 if keyword_hit else 0
        results.append(
            {
                "id": case.get("id"),
                "category": case.get("category"),
                "query": case["query"],
                "kb_hit": kb_hit,
                "keyword_hit": keyword_hit,
                "filters": filters,
                "top_result_preview": documents[0]["content"][:120] if documents else "",
            }
        )

    summary = {
        "total_cases": len(cases),
        "keyword_hit_cases": hit_count,
        "keyword_hit_rate": round((hit_count / len(cases) * 100) if cases else 0.0, 2),
        "results": results,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()