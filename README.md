# BipedalWalker-RL

RL experiments on BipedalWalkerHardcore-v3 (SAC, PPO, TD3) with obstacle shaping and CLI tools.

## 20-Episode Benchmark
| Model | Mean | Max | Falls |
|---|---:|---:|---:|
| SAC 4M (Baseline) | 63.7 | 294.8 | 8/20 |
| SAC 6.5M (ft_3m) | 60.0 | - | 7/20 |
| SAC 5.5M (obs_2m) | 59.1 | 292.9 | 7/20 |
| SAC 6M (obs_2m final) | 37.0 | 283.7 | 10/20 |

## Findings
- 4M SAC is the strongest baseline; large square obstacles remain the main failure mode.
- Extended fine-tuning and shaping peak mid-run and degrade later.

