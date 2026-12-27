"""Run embodied robotics experiments without physical hardware."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Run the lifelong learning curriculum")
    train.add_argument("output", type=Path)
    train.add_argument("--seeds", type=int, default=3)
    train.add_argument("--seed-start", type=int, default=0)
    train.add_argument("--training", type=int, default=20)
    train.add_argument("--testing", type=int, default=6)
    train.add_argument("--workers", type=int, default=4)
    train.add_argument("--regimes", nargs="+", choices=("lifelong", "reset", "primitive", "frozen-prior"),
                       default=["lifelong", "reset", "primitive", "frozen-prior"])
    report = commands.add_parser("report", help="Summarize a completed lifetime campaign")
    report.add_argument("output", type=Path)
    studio = commands.add_parser("studio", help="Open a continuous simulator replay")
    studio.add_argument("output", type=Path)
    physics = commands.add_parser("physics", help="Independent MuJoCo drivetrain validation")
    physics.add_argument("output", type=Path)
    physics.add_argument("--campaign", type=Path)
    physics.add_argument("--view", action="store_true")
    args = parser.parse_args()
    if args.command == "train":
        if min(args.seeds, args.workers) < 1 or args.seed_start < 0 or not 1 <= args.testing <= 200 or not 4 <= args.training <= 400:
            parser.error("Use 4–400 training and 1–200 testing episodes, plus positive seed and worker counts.")
        from .lifetime import benchmark
        benchmark(args.output, args.seeds, args.training, args.testing, args.workers, args.regimes, args.seed_start)
    elif args.command == "report":
        from .report import report_lifetime
        report_lifetime(args.output)
    elif args.command == "studio":
        from .studio import open_studio
        open_studio(args.output)
    else:
        from .physics import validate
        validate(args.output, args.campaign, args.view)


if __name__ == "__main__":
    main()
