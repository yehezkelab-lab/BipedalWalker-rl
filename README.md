# BipedalWalker-RL

RL experiments on BipedalWalkerHardcore-v3 (SAC, PPO, TD3) with obstacle shaping and CLI tools.

## 20-Episode Benchmark (SAC)
| Model | Mean | Max | Falls |
|---|---:|---:|---:|
| SAC 4M (Baseline) | 63.7 | 294.8 | 8/20 |
| SAC 6.5M (ft_3m) | 60.0 | - | 7/20 |
| SAC 5.5M (obs_2m) | 59.1 | 292.9 | 7/20 |
| SAC 6M (obs_2m final) | 37.0 | 283.7 | 10/20 |

## PPO & TD3 Notes
- PPO and TD3 were evaluated alongside SAC, but SAC provided the strongest baseline and stability on BipedalWalkerHardcore-v3.
- Further fine-tuning and reward shaping focused on SAC rather than splitting effort across PPO and TD3.
- Large square obstacles remain the primary failure mode across runs.

