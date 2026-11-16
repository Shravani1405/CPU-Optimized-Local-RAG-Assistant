import json, pathlib

results_path = pathlib.Path(__file__).resolve().parents[1] / 'scratch' / 'evaluation_results_100_subset.json'
with results_path.open('r', encoding='utf-8') as f:
    data = json.load(f)

false_cases = [r for r in data if not r.get('is_correct')]
print(f'Number of incorrect cases: {len(false_cases)}')
for i, rec in enumerate(false_cases, 1):
    print('\n--- Case', i, '---')
    print('Question:', rec.get('question'))
    print('Answer:', rec.get('answer'))
    print('Refusal expected:', rec.get('refusal_expected'))
    print('Citation correct:', rec.get('citation_correct'))
    print('Citations:', rec.get('citations'))
    print('Expected PDF:', rec.get('expected_pdf'))
    print('---')

