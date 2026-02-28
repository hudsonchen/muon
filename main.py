#!/usr/bin/env python3
import argparse
import json
import os
import pickle
import time

import matplotlib.pyplot as plt
import torch

from benchmark import pick_device, train_one_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Single-run CIFAR-10 benchmark")
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--optimizer",
        default="muon",
        choices=["muon", "adamw"],
    )
    parser.add_argument("--save_path", type=str, default="./results/")

    return parser


def create_dir(args):
    if args.seed is None:
        args.seed = int(time.time())
    lr_tag = args.lr if args.lr is not None else "default"
    run_name = (
        f"dataset_cifar10"
        f"__optimizer_{args.optimizer}"
        f"__lr_{lr_tag}"
        f"__epochs_{args.epochs}"
        f"__batch_size_{args.batch_size}"
        f"__seed_{args.seed}"
    )
    args.save_path = os.path.join(args.save_path, run_name)
    os.makedirs(args.save_path, exist_ok=True)
    with open(f"{args.save_path}/configs", "wb") as handle:
        pickle.dump(vars(args), handle, protocol=pickle.HIGHEST_PROTOCOL)
    return args


def main() -> None:
    args = build_parser().parse_args()
    args = create_dir(args)
    device = pick_device(args.device)

    print(f"Running on device: {device}")
    print(
        f"Optimizer: {args.optimizer} | Seed: {args.seed} | "
        f"LR: {args.lr if args.lr is not None else 'default'} | Epochs: {args.epochs}"
    )

    torch.backends.cudnn.benchmark = True

    res = train_one_run(
        optimizer_name=args.optimizer,
        seed=args.seed,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        workers=args.workers,
        device=device,
        lr=args.lr,
    )

    result_payload = {
        "optimizer": res.optimizer,
        "seed": res.seed,
        "best_acc": res.best_acc,
        "final_acc": res.final_acc,
        "final_test_loss": res.final_test_loss,
        "time_sec": res.time_sec,
        "test_loss_trajectory": res.test_loss_trajectory,
    }
    result_path = f"{args.save_path}/result.json"
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(result_payload, handle, indent=2)

    trajectory_path = f"{args.save_path}/test_loss_trajectory.json"
    trajectory_payload = {
        "epochs": list(range(1, len(res.test_loss_trajectory) + 1)),
        "test_loss": res.test_loss_trajectory,
    }
    with open(trajectory_path, "w", encoding="utf-8") as handle:
        json.dump(trajectory_payload, handle, indent=2)

    fig_path = f"{args.save_path}/test_loss_trajectory.png"
    epochs = list(range(1, len(res.test_loss_trajectory) + 1))
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, res.test_loss_trajectory, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Test Loss")
    plt.title("Test Loss Trajectory")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()

    print("\n=== Result ===")
    print(
        f"best={res.best_acc:.2f}% | final={res.final_acc:.2f}% | final_test_loss={res.final_test_loss:.4f} | "
        f"time={res.time_sec:.1f}s"
    )
    print(f"Saved result to: {result_path}")
    print(f"Saved test-loss trajectory to: {trajectory_path}")
    print(f"Saved test-loss figure to: {fig_path}")


if __name__ == "__main__":
    main()
