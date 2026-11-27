# Author: [SunMuzihang] | Student ID: [2260031490]

"""Run multi-seed translation experiments and aggregate test BLEU.

Example:
    python scripts/run_translation_experiments.py \
        --systems transformer,gru --seeds 13 42 2024 --max-sentences 1000
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from inference.bleu import mean_std


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transformer-config",
        type=str,
        default="configs/transformer_iwslt2017.yaml",
    )
    parser.add_argument(
        "--gru-config",
        type=str,
        default="configs/gru_iwslt2017.yaml",
    )
    parser.add_argument(
        "--systems",
        type=str,
        default="transformer,gru",
        help="Comma-separated systems: transformer,gru.",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[13, 42, 2024]
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--max-sentences",
        type=int,
        default=1000,
        help="0 means the full test split.",
    )
    parser.add_argument(
        "--eval-subdir",
        type=str,
        default="test_avg",
        help="Subdirectory under each seed for BLEU outputs.",
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--max-valid-bleu", type=int, default=None)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_command(command: list[str]) -> None:
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    args = parse_args()
    config_paths = {
        "transformer": args.transformer_config,
        "gru": args.gru_config,
    }
    systems = [name.strip() for name in args.systems.split(",") if name.strip()]
    if not systems:
        raise ValueError("No systems selected.")

    results: list[dict] = []
    dataset_name = None

    for system in systems:
        if system not in config_paths:
            raise ValueError(f"Unknown system {system!r}.")
        config = load_config(config_paths[system])
        dataset_name = Path(config["data"]["path"]).name
        checkpoint_root = Path(config["training"]["checkpoint_dir"])
        results_root = Path(config["training"]["results_dir"])

        for seed in args.seeds:
            checkpoint_dir = checkpoint_root / f"seed{seed}"
            results_dir = results_root / f"seed{seed}"

            if not args.skip_train:
                command = [
                    sys.executable,
                    "scripts/train_translation.py",
                    "--config",
                    config_paths[system],
                    "--seed",
                    str(seed),
                    "--device",
                    args.device,
                ]
                if args.steps is not None:
                    command.extend(["--steps", str(args.steps)])
                if args.max_valid_bleu is not None:
                    command.extend(
                        ["--max-valid-bleu", str(args.max_valid_bleu)]
                    )
                run_command(command)

            checkpoint = checkpoint_dir / "avg.pt"
            if not checkpoint.exists():
                checkpoint = checkpoint_dir / "best.pt"

            eval_dir = results_dir / args.eval_subdir
            if not args.skip_eval:
                if not checkpoint.exists():
                    print(
                        f"[{system} seed {seed}] no checkpoint found; skipping.",
                        flush=True,
                    )
                    continue
                command = [
                    sys.executable,
                    "scripts/evaluate_bleu.py",
                    "--config",
                    config_paths[system],
                    "--checkpoint",
                    str(checkpoint),
                    "--split",
                    "test",
                    "--output",
                    str(eval_dir),
                    "--device",
                    args.device,
                ]
                if args.max_sentences > 0:
                    command.extend(
                        ["--max-sentences", str(args.max_sentences)]
                    )
                run_command(command)

            bleu_path = eval_dir / "bleu.json"
            if not bleu_path.exists():
                continue
            bleu = json.loads(bleu_path.read_text(encoding="utf-8"))
            results.append(
                {
                    "system": system,
                    "seed": seed,
                    "bleu": float(bleu["bleu"]),
                    "chrf": float(bleu["chrf"]),
                    "checkpoint": str(checkpoint),
                }
            )

    if not results:
        print("No results collected.")
        return

    output_root = Path("results/translation") / (dataset_name or "unknown")
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["system", "seed", "bleu", "chrf", "checkpoint"])
        for result in results:
            writer.writerow(
                [
                    result["system"],
                    result["seed"],
                    f"{result['bleu']:.4f}",
                    f"{result['chrf']:.4f}",
                    result["checkpoint"],
                ]
            )

    summary: dict[str, dict[str, float]] = {}
    for system in systems:
        values = [
            result["bleu"] for result in results if result["system"] == system
        ]
        if values:
            mean, std = mean_std(values)
            summary[system] = {
                "mean_bleu": mean,
                "std_bleu": std,
                "n": len(values),
            }

    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    labels = list(summary)
    means = [summary[label]["mean_bleu"] for label in labels]
    stds = [summary[label]["std_bleu"] for label in labels]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar(labels, means, yerr=stds, capsize=5)
    axis.set_ylabel("Test BLEU")
    axis.set_title("Transformer vs GRU baseline")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(output_root / "bleu_comparison.png", dpi=150)
    plt.close(figure)

    print(json.dumps(summary, indent=2))
    print(f"summary written to {summary_path}")


if __name__ == "__main__":
    main()
