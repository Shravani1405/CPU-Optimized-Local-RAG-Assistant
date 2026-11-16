import json
from pathlib import Path

def main():
    # Load evaluation results (JSON array)
    results_path = Path(__file__).resolve().parents[1] / 'scratch' / 'evaluation_results_100_subset.json'
    with results_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    total = len(data)
    answerable = 0
    correct_answers = 0
    abstention_expected = 0
    correct_abstentions = 0
    citation_correct = 0
    citation_expected = 0
    for rec in data:
        if rec.get('refusal_expected'):
            abstention_expected += 1
            if rec.get('is_correct'):
                correct_abstentions += 1
        else:
            answerable += 1
            if rec.get('is_correct'):
                correct_answers += 1
        # citation evaluation – only if citations were expected (non‑empty list)
        if rec.get('citations'):
            citation_expected += 1
            if rec.get('citation_correct'):
                citation_correct += 1
    factual_accuracy = (correct_answers / answerable * 100) if answerable else 0.0
    abstention_accuracy = (correct_abstentions / abstention_expected * 100) if abstention_expected else 0.0
    citation_accuracy = (citation_correct / citation_expected * 100) if citation_expected else 0.0
    # Token‑per‑second average
    total_tokens = sum(rec.get('tokens_est', 0) for rec in data)
    total_latency = sum(rec.get('latency_s', 0) for rec in data)
    tps = (total_tokens / total_latency) if total_latency else 0.0
    # Print summary
    report = {
        "total_cases": total,
        "answerable_cases": answerable,
        "factual_accuracy_pct": round(factual_accuracy, 2),
        "abstention_cases": abstention_expected,
        "abstention_accuracy_pct": round(abstention_accuracy, 2),
        "citation_accuracy_pct": round(citation_accuracy, 2),
        "tokens_per_second": round(tps, 2),
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
