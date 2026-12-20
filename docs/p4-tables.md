
# P4 report (generated from /home/ztx/cp-agent/runs/p4/*/results.jsonl)

## Task 1 - serial vs concurrent

| job | concurrency | n | wall s | s/problem | pass@1 | 95% CI |
|---|---|---|---|---|---|---|
| t1_serial | 1 | 20 | n/a (resumed) | - | 65.0% | 45.0-85.0% |
| t1_concurrent | 4 | 20 | 543.2 | 27.2 | 50.0% | 30.0-70.0% |
| t1_replay_serial | 1 | 19 (+1 err) | 13.0 | 0.7 | 52.6% | 31.6-73.7% |
| t1_replay_concurrent | 4 | 19 (+1 err) | 7.6 | 0.4 | 52.6% | 31.6-73.7% |

`n` counts scored problems; a row with an error is excluded from `n` and shown as `(+k err)`. The comparison lines below count every id present in both files.

live_serial_vs_concurrent: n=20 verdict_agreement=55.0% pass_agreement=65.0% code_identical=0.0%
  diff codeforces_1548_D1_eec97595: {'verdict': 'AC', 'passed': True, 'iters': 2} vs {'verdict': 'WA', 'passed': False, 'iters': 1}
  diff codeforces_1552_D_7638f833: {'verdict': 'WA', 'passed': False, 'iters': 2} vs {'verdict': 'AC', 'passed': True, 'iters': 2}
  diff codeforces_1553_A_2f16c53b: {'verdict': 'AC', 'passed': True, 'iters': 1} vs {'verdict': 'WA', 'passed': False, 'iters': 3}
  diff codeforces_1562_E_44815966: {'verdict': 'CE', 'passed': False, 'iters': 3} vs {'verdict': 'WA', 'passed': False, 'iters': 3}
  diff codeforces_1567_C_37ef6d0b: {'verdict': 'WA', 'passed': False, 'iters': 3} vs {'verdict': 'AC', 'passed': True, 'iters': 3}
  diff codeforces_1572_C_e0320773: {'verdict': 'AC', 'passed': True, 'iters': 3} vs {'verdict': 'WA', 'passed': False, 'iters': 3}
  diff codeforces_1572_E_6b6e67b7: {'verdict': 'CE', 'passed': False, 'iters': 3} vs {'verdict': 'WA', 'passed': False, 'iters': 3}
  diff codeforces_1572_F_00f3d332: {'verdict': 'AC', 'passed': True, 'iters': 1} vs {'verdict': 'WA', 'passed': False, 'iters': 3}
  diff codeforces_1573_A_7b1b68dd: {'verdict': 'AC', 'passed': True, 'iters': 3} vs {'verdict': 'WA', 'passed': False, 'iters': 3}

replay_serial_vs_concurrent: n=20 verdict_agreement=100.0% pass_agreement=100.0% code_identical=100.0%

## Task 2 - scale-up

n=270 errors=0 pass@1=80.0% (95% CI 75.2-84.8%)
verdicts={'AC': 216, 'WA': 50, 'CE': 3, 'RE': 1}
avg_iters=1.43 prompt=3428.7 completion=1577.0
latency median=5.2s p95=33.0s max=471.4s
truncated_steps=9 samples_ac_but_eval_fail=10 not_ac_but_pass=0

| split | n | passed | pass@1 | 95% CI |
|---|---|---|---|---|
| dev | 200 | 169 | 84.5% | 79.0-89.5% |
| test | 50 | 37 | 74.0% | 60.0-86.0% |
| valid | 20 | 10 | 50.0% | 30.0-70.0% |

| bucket | n | passed | pass@1 | 95% CI |
|---|---|---|---|---|
| 800-1600 | 260 | 215 | 82.7% | 78.1-87.3% |
| other_rated | 10 | 1 | 10.0% | 0.0-30.0% |

## Task 3 - ablation (paired, same 40 dev problems)

| pair | base | variant | Δpp | 95% CI | base_only | var_only | McNemar p | iters | completion tok |
|---|---|---|---|---|---|---|---|---|---|
| thinking | 33/40 | 40/40 | 17.5 | 7.5-30.0 | 0 | 7 | 0.0156 | 1.38->1.0 | 980.7->5184.9 |
| max_tokens | 33/40 | 31/40 | -5.0 | -17.5-7.5 | 5 | 3 | 0.7266 | 1.38->1.45 | 980.7->1429.2 |
| reflect | 33/40 | 31/40 | -5.0 | -17.5-10.0 | 5 | 3 | 0.7266 | 1.38->1.43 | 980.7->868.3 |
| stress | 33/40 | 31/40 | -5.0 | -17.5-7.5 | 5 | 3 | 0.7266 | 1.38->1.68 | 980.7->1493.5 |

### Replication (test 800-1600, n=50, independent of the dev40 subset)

| pair | off | on | Δpp | 95% CI | off_only | on_only | McNemar p | iters | completion tok |
|---|---|---|---|---|---|---|---|---|---|
| thinking_replication | 42/50 | 50/50 | 16.0 | 6.0-26.0 | 0 | 8 | 0.0078 | 1.44->1.02 | 1214.5->5787.4 |

noise floor (abl_base vs scale on the same 40 dev problems, same config): verdict_agreement=77.5% pass_agreement=77.5%
