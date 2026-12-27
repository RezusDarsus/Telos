"""Run and inspect the autonomous navigation research benchmark."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

from . import gemini
from .experiment import ARMS, LOCAL_ARMS, PRIORS, run


def run_benchmark(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if len(set(args.arms)) != len(args.arms) or len(set(args.priors)) != len(args.priors):
        parser.error("Arms and prior levels must be unique.")
    if args.seeds < 1 or args.seed_start < 0 or args.workers < 1:
        parser.error("Use positive seed and worker counts and a nonnegative seed start.")
    if not 24 <= args.budget <= 1000 or not 5 <= args.eval_worlds <= 500:
        parser.error("Use 24-1000 episodes per generation and 5-500 evaluation worlds per split.")
    if any(ARMS[arm].gemini for arm in args.arms) and not gemini.available():
        parser.error("Gemini arms require GEMINI_API_KEY or GOOGLE_API_KEY.")
    if any(ARMS[arm].gemini for arm in args.arms) and args.workers != 1:
        parser.error("Use one worker for a rate-limited live Gemini run.")

    paths = []
    for arm in args.arms:
        priors = args.priors if ARMS[arm].uses_prior else ["none"]
        for prior in priors:
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                paths.append((seed, arm, prior, args.budget, args.eval_worlds,
                              args.output / "runs" / f"{arm}_p{prior}_s{seed:03d}"))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "os": platform.platform(), "configuration": {**vars(args), "output": str(args.output)},
        "planned_runs": [str(path[-1].relative_to(args.output)) for path in paths],
        "status": "running",
    }

    def write_manifest():
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def report_run(summary: dict) -> None:
        print(f"Finished {summary['arm']} | prior {summary['prior']} | seed {summary['seed']} "
              f"| {summary['train_episodes']} episodes | {summary['train_steps']} steps", flush=True)

    write_manifest()
    try:
        if args.workers == 1:
            for parameters in paths:
                report_run(run(*parameters))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                pending = [pool.submit(run, *parameters) for parameters in paths]
                for job in as_completed(pending):
                    report_run(job.result())
    except BaseException:
        manifest["status"] = "incomplete"
        write_manifest()
        raise
    manifest["status"] = "complete"
    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_manifest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    benchmark = commands.add_parser("run", help="Run a new experiment matrix")
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--arms", nargs="+", choices=ARMS, default=list(LOCAL_ARMS))
    benchmark.add_argument("--priors", nargs="+", choices=PRIORS, default=["50"])
    benchmark.add_argument("--seeds", type=int, default=3)
    benchmark.add_argument("--seed-start", type=int, default=0)
    benchmark.add_argument("--budget", type=int, default=64, help="Twin episodes per generation")
    benchmark.add_argument("--eval-worlds", type=int, default=10, help="Worlds per frozen split per seed")
    benchmark.add_argument("--workers", type=int, default=1)
    report = commands.add_parser("report", help="Generate tables and figures")
    report.add_argument("output", type=Path)
    replay = commands.add_parser("replay", help="Verify a saved run by rerunning its showcased trajectory")
    replay.add_argument("path", type=Path)
    studio = commands.add_parser("studio", help="Open the desktop simulator and campaign viewer")
    studio.add_argument("--results", type=Path, default=Path("results"))
    studio.add_argument("--campaign", default="", help="Select a campaign on launch")
    args = parser.parse_args()
    if args.command == "run":
        run_benchmark(args, parser)
    elif args.command == "replay":
        from .replay import replay
        replay(args.path)
    elif args.command == "studio":
        from .studio import open_studio
        open_studio(args.results, args.campaign)
    else:
        from .report import render
        render(args.output)


if __name__ == "__main__":
    main()
