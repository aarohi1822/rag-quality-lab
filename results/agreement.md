Faithfulness methods vs my labels on 30 answers (I labelled 93% of them faithful). 95% bootstrap CI for kappa.

| Method | Accuracy | Cohen's kappa [95% CI] | Says 'faithful' | Missed unfaithful (human no, method yes) | False alarms (human yes, method no) |
|---|---|---|---|---|---|
| LLM judge (gpt-oss-120b) | 0.93 | 0.46 [-0.07 to 1.00] | 93% | 1 | 1 |
| Sentence NLI (threshold 0.5) | 0.60 | 0.03 [-0.18 to 0.26] | 60% | 1 | 11 |
| Baseline: always 'faithful' | 0.93 | 0.00 [0.00 to 0.00] | 100% | 2 | 0 |

NLI threshold sweep (chosen on the same labels, so optimistic):

| Threshold | Accuracy | kappa | Says 'faithful' |
|---|---|---|---|
| 0.1 | 0.73 | 0.10 | 73% |
| 0.2 | 0.67 | 0.06 | 67% |
| 0.3 | 0.63 | 0.05 | 63% |
| 0.4 | 0.60 | 0.03 | 60% |
| 0.5 | 0.60 | 0.03 | 60% |
| 0.6 | 0.57 | 0.02 | 57% |
| 0.7 | 0.53 | 0.01 | 53% |
| 0.8 | 0.50 | 0.00 | 50% |
| 0.9 | 0.47 | -0.01 | 47% |

Rows where at least one method disagrees with me: q001, q006, q007, q013, q015, q018, q022, q025, q031, q039, q041, q043, q049
