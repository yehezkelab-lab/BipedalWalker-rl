import argparse
from pathlib import Path
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.callbacks import CheckpointCallback

MODELS_DIR = Path("models")
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"

ALGOS = {
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
}


class LargeObstacleShapingWrapper(gym.Wrapper):
    """Rewards forward drive and knee/hip lift when LiDAR detects a close obstacle ahead."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        vx = float(obs[2])
        front_lidar = float(np.min(obs[14:20]))  # closer to 0 = closer obstacle ahead

        if front_lidar < 0.45:
            # Encourage lifting legs (knee bend / hip flexion) while approaching an obstacle
            leg_lift = max(abs(float(obs[6])), abs(float(obs[11]))) + 0.5 * max(float(obs[4]), float(obs[9]), 0.0)
            if vx > 0.05:
                reward += 0.08 * min(vx, 1.0) + 0.04 * min(leg_lift, 1.5)
            else:
                # Penalize stalling right against a big block
                reward -= 0.05

        return obs, float(reward), terminated, truncated, info


def env_tag(env_name: str) -> str:
    return "bipedal_hardcore" if "Hardcore" in env_name else "bipedal"


def model_path(algo: str, env_name: str, timesteps: int, tag: str | None = None) -> Path:
    suffix = f"_{tag}" if tag else ""
    return MODELS_DIR / f"{algo.lower()}_{env_tag(env_name)}_{timesteps}{suffix}.zip"


def make_env(env_name: str, render: bool = False, obstacle_shaping: bool = False):
    render_mode = "human" if render else None
    env = gym.make(env_name, render_mode=render_mode)
    if obstacle_shaping:
        env = LargeObstacleShapingWrapper(env)
    return env


def train_model(
    algo: str,
    env_name: str,
    timesteps: int,
    checkpoint_freq: int = 0,
    load_path: str | None = None,
    learning_rate: float | None = None,
    ent_coef: str | float | None = None,
    obstacle_shaping: bool = False,
    tag: str | None = None,
):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    env = make_env(env_name, render=False, obstacle_shaping=obstacle_shaping)
    algo_cls = ALGOS[algo.lower()]

    parsed_ent = None
    if ent_coef is not None:
        parsed_ent = ent_coef if ent_coef == "auto" else float(ent_coef)

    if load_path:
        src = Path(load_path)
        if not src.exists():
            env.close()
            raise FileNotFoundError(f"Base model not found: {src}")
        custom_objects = {}
        if learning_rate is not None:
            custom_objects["learning_rate"] = learning_rate
            custom_objects["lr_schedule"] = lambda _: learning_rate
        model = algo_cls.load(str(src), env=env, custom_objects=custom_objects or None)
        if learning_rate is not None:
            model.learning_rate = learning_rate
        if parsed_ent is not None and hasattr(model, "ent_coef"):
            model.ent_coef = parsed_ent
        print(f"Loaded base model from: {src}")
    else:
        kwargs = {}
        if learning_rate is not None:
            kwargs["learning_rate"] = learning_rate
        if parsed_ent is not None and algo.lower() == "sac":
            kwargs["ent_coef"] = parsed_ent
        model = algo_cls("MlpPolicy", env, verbose=1, **kwargs)

    callbacks = []
    if checkpoint_freq > 0:
        run_name = f"{algo.lower()}_{env_tag(env_name)}{f'_{tag}' if tag else ''}"
        run_ckpt_dir = CHECKPOINTS_DIR / run_name
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            CheckpointCallback(
                save_freq=checkpoint_freq,
                save_path=str(run_ckpt_dir),
                name_prefix=run_name,
            )
        )

    try:
        model.learn(
            total_timesteps=timesteps,
            callback=callbacks or None,
            reset_num_timesteps=not bool(load_path),
        )
        out_file = model_path(algo, env_name, timesteps, tag=tag)
        model.save(str(out_file))
        print(f"Saved model to: {out_file}")
    finally:
        env.close()


def evaluate_model(
    algo: str,
    env_name: str,
    timesteps: int,
    episodes: int,
    render: bool = False,
    load_path: str | None = None,
    tag: str | None = None,
):
    path = Path(load_path) if load_path else model_path(algo, env_name, timesteps, tag=tag)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    algo_cls = ALGOS[algo.lower()]
    env = make_env(env_name, render=render, obstacle_shaping=False)
    model = algo_cls.load(str(path), env=env)

    rewards = []
    falls = 0

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=100 + ep)
            done = False
            ep_reward = 0.0

            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_reward += float(reward)
                done = terminated or truncated

            rewards.append(ep_reward)
            if ep_reward < 0:
                falls += 1
    finally:
        env.close()

    mean_rew = sum(rewards) / len(rewards)
    variance = sum((r - mean_rew) ** 2 for r in rewards) / len(rewards)
    std_rew = variance ** 0.5
    return {
        "mean": mean_rew,
        "std": std_rew,
        "min": min(rewards),
        "max": max(rewards),
        "falls": falls,
        "episodes": episodes,
    }


def eval_checkpoints(algo: str, env_name: str, ckpt_dir: str, episodes: int):
    folder = Path(ckpt_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {folder}")

    files = sorted(folder.glob("*.zip"), key=lambda p: p.stat().st_mtime)
    if not files:
        print(f"אין קובצי צ'קפוינט ב-{folder}")
        return

    print(f"\nבדיקת צ'קפוינטים ב-{folder} על {episodes} פרקים:")
    print("צ'קפוינט                                 |    ממוצע |  סטיית תקן |  מינימום |  מקסימום |  נפילות")
    print("-" * 96)
    for f in files:
        res = evaluate_model(algo, env_name, 0, episodes, render=False, load_path=str(f))
        print(
            f"{f.name:<40} | {res['mean']:>8.1f} | {res['std']:>11.1f} | "
            f"{res['min']:>8.1f} | {res['max']:>8.1f} | {res['falls']:>2}/{res['episodes']}"
        )


def compare_models(env_name: str, timesteps: int, episodes: int, tag: str | None = None):
    label = f"{timesteps:,} צעדי אימון" + (f" ({tag})" if tag else "")
    print(f"\nהשוואה ב-{env_name} על {episodes} פרקים זהים ({label}):")
    print("אלגוריתם   |    ממוצע |  סטיית תקן |  מינימום |  מקסימום |  נפילות")
    print("-" * 72)

    for algo in ("ppo", "sac", "td3"):
        try:
            res = evaluate_model(algo, env_name, timesteps, episodes, render=False, tag=tag)
            print(
                f"{algo.upper():<10} | {res['mean']:>8.1f} | {res['std']:>11.1f} | "
                f"{res['min']:>8.1f} | {res['max']:>8.1f} | {res['falls']:>2}/{res['episodes']}"
            )
        except FileNotFoundError:
            print(f"{algo.upper():<10} | חסר קובץ מודל עבור {timesteps} צעדים")


def main():
    parser = argparse.ArgumentParser(description="BipedalWalker RL Benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_p = subparsers.add_parser("train")
    train_p.add_argument("--algo", choices=ALGOS.keys(), required=True)
    train_p.add_argument("--env", default="BipedalWalker-v3")
    train_p.add_argument("--timesteps", type=int, default=1_000_000)
    train_p.add_argument("--checkpoint-freq", type=int, default=0)
    train_p.add_argument("--load-path", default=None)
    train_p.add_argument("--learning-rate", type=float, default=None)
    train_p.add_argument("--ent-coef", default=None)
    train_p.add_argument("--obstacle-shaping", action="store_true")
    train_p.add_argument("--tag", default=None)

    play_p = subparsers.add_parser("play")
    play_p.add_argument("--algo", choices=ALGOS.keys(), required=True)
    play_p.add_argument("--env", default="BipedalWalker-v3")
    play_p.add_argument("--timesteps", type=int, default=1_000_000)
    play_p.add_argument("--episodes", type=int, default=3)
    play_p.add_argument("--load-path", default=None)
    play_p.add_argument("--tag", default=None)

    comp_p = subparsers.add_parser("compare")
    comp_p.add_argument("--env", default="BipedalWalker-v3")
    comp_p.add_argument("--timesteps", type=int, default=1_000_000)
    comp_p.add_argument("--episodes", type=int, default=20)
    comp_p.add_argument("--tag", default=None)

    ckpt_p = subparsers.add_parser("eval-checkpoints")
    ckpt_p.add_argument("--algo", choices=ALGOS.keys(), required=True)
    ckpt_p.add_argument("--env", default="BipedalWalkerHardcore-v3")
    ckpt_p.add_argument("--dir", required=True)
    ckpt_p.add_argument("--episodes", type=int, default=20)

    args = parser.parse_args()

    if args.command == "train":
        train_model(
            args.algo,
            args.env,
            args.timesteps,
            args.checkpoint_freq,
            load_path=args.load_path,
            learning_rate=args.learning_rate,
            ent_coef=args.ent_coef,
            obstacle_shaping=args.obstacle_shaping,
            tag=args.tag,
        )
    elif args.command == "play":
        evaluate_model(
            args.algo,
            args.env,
            args.timesteps,
            args.episodes,
            render=True,
            load_path=args.load_path,
            tag=args.tag,
        )
    elif args.command == "compare":
        compare_models(args.env, args.timesteps, args.episodes, tag=args.tag)
    elif args.command == "eval-checkpoints":
        eval_checkpoints(args.algo, args.env, args.dir, args.episodes)


if __name__ == "__main__":
    main()