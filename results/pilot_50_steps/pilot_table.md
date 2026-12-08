| Metric (mean ± SD over 50 training steps, 1 seed, GSM8K train prompts) | GRPO | DGRPO (Method 1) | DGRPO − GRPO, paired per step (bootstrap 95% CI) |
|---|---|---|---|
| Steps with ≥1 exact-match-correct completion (of 8) | 20/50 = 40% (95% CI 28%–54%) | 19/50 = 38% (95% CI 26%–52%) | -2 pp (95% CI -14 to +10 pp) |
| Exact-match-correct completions per step (of 8), mean ± SD (total) | 0.72 ± 1.28 (36/400) | 0.84 ± 1.48 (42/400)¹ | +0.12 (95% CI -0.22 to +0.46) |
| Format reward per step (xmlcount + soft + strict + int) | -0.230 ± 0.241 | -0.202 ± 0.235 | +0.028 (95% CI -0.007 to +0.064) |
| Completion length (tokens, group mean) | 247.5 ± 77.9 | 246.2 ± 78.9 | -1.3 (95% CI -9.6 to +7.4) |
| KL divergence to the reference model | 0.0028 ± 0.0047 | 0.0024 ± 0.0028 | -0.0004 (95% CI -0.0020 to +0.0009) |
| Total reward per step (what each run optimised) | -0.050 ± 0.484 | 0.017 ± 0.549 | not comparable: DGRPO's includes the bonus |
| Rarity bonus per completion on steps with ≥1 correct | n/a | 0.023 | n/a |
| Steps where `soft_format` / `strict_format` reward was non-zero | 0/50, 0/50 | 0/50, 0/50 | both never fired |
| Wall-clock for 50 steps, 1× NVIDIA A100-SXM4-40GB | 08:36 | 08:18 |  |

¹ DGRPO logs exact-match reward and bonus as one number, so its correct count is inferred as ⌊4 × logged value⌋ (exact while the summed bonus at a step is below 4). Check: every inferred count is ≤ the number of all-digit answers that `int_reward_func` logged at that step; this passes on all 50 steps. The first 2 steps logged identical metrics in both runs, consistent with both runs seeing the same prompts in the same order (the pairing assumption behind the last column).
