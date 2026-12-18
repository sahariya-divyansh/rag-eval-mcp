# Refusal threshold sweep

Extractive answerer, hybrid retrieval, k=3, bundled question set (56 questions, 6 unanswerable).
Generated with `rag-eval sweep`.

| threshold | accuracy | answerable accuracy | unanswerable refused | false refusals |
|---:|---:|---:|---:|---:|
| 0.15 | 76.8% | 86.0% | 0% | 0 |
| 0.25 | 78.6% | 86.0% | 17% | 2 |
| 0.35 | 78.6% | 84.0% | 33% | 4 |
| 0.45 | 78.6% | 82.0% | 50% | 5 |
| 0.55 | 78.6% | 78.0% | 83% | 8 |
| 0.65 | 69.6% | 68.0% | 83% | 14 |
