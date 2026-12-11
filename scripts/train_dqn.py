"""Phase 5: train DQN for one seed; keep the checkpoint with the best validation score.

Usage:  python scripts/train_dqn.py --seed 0            (default settings: see FINAL in abr/dqn.py)
        python scripts/train_dqn.py --seed 0 --steps 1000000 --lr 5e-5 --out dqn_tuning/long_lr5e-5
        python scripts/train_dqn.py --seed 0 --mu 1.0 --out dqn_mu1     (freeze-penalty experiment)
Outputs: results/<out>/seed_<s>.zip (best model on validation), results/<out>/history_seed_<s>.csv
Run seeds 0, 1, 2, then:  python scripts/compare_val.py
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abr import config  # noqa: E402
from abr.dqn import DQNPlayer, ScaledReward, ValCheckpoint, make_dqn  # noqa: E402
from abr.env import make_env  # noqa: E402
from abr.evaluate import evaluate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--lr", type=float, default=None, help="learning rate (default: abr/dqn.py)")
    ap.add_argument("--mu", type=float, default=config.REBUFFER_PENALTY, help="freeze penalty in the reward")
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--out", default="dqn_final", help="folder under results/")
    args = ap.parse_args()
    torch.set_num_threads(1)

    out = config.RESULTS_DIR / args.out
    out.mkdir(parents=True, exist_ok=True)
    val_env = make_env("val", rebuffer_penalty=args.mu)

    def val_score(model):
        player = DQNPlayer(model)
        return evaluate(lambda e, o: player.act_obs(o), "dqn", env=val_env)["qoe_per_chunk"].mean()

    overrides = {} if args.lr is None else {"learning_rate": args.lr}
    model = make_dqn(ScaledReward(make_env("train", rebuffer_penalty=args.mu)), seed=args.seed, **overrides)
    cb = ValCheckpoint(val_score, args.eval_every, out / f"seed_{args.seed}", log=lambda m: print(m, flush=True))
    t = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    pd.DataFrame(cb.history).assign(seed=args.seed).to_csv(out / f"history_seed_{args.seed}.csv", index=False)
    print(f"seed {args.seed}: best val {cb.best:+.3f} QoE/chunk, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
