# Rejected episodes breakdown

- Total episodes: 600
- Rejected: 197

## By generation

| Source | Total | Rejected | Kept |
|---|---|---|---|
| expert | 400 | 0 | 400 |
| noisy | 200 | 197 | 3 |

## By reason (multi-label)

| Reason | Count | Expert | Noisy | Failed | Succeeded |
|---|---|---|---|---|---|
| high_jerk | 99 | 0 | 99 | 98 | 1 |
| outlier | 5 | 0 | 5 | 5 | 0 |
| task_failure | 196 | 0 | 196 | 196 | 0 |

## Rejected by outcome

- failed: 196
- succeeded: 1

## Reason combinations

- high_jerk+task_failure: 96
- task_failure: 95
- outlier+task_failure: 3
- high_jerk+outlier+task_failure: 2
- high_jerk: 1
