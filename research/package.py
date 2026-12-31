"""Build a portable review copy with original checkpoints and selected grid traces."""
import argparse
import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
GRID = {
    "benchmark": ["E_p50_s003"],
    "scale-benchmark": ["A_pnone_s300", "D-local_p50_s300", "E_p50_s300"],
    "scale-ablations": ["E_p50_s300", "E-no-evolution_p50_s300"],
    "library-factorial": [f"Library-{weights}-{beliefs}_p50_s400"
                          for weights in ("static", "adaptive") for beliefs in ("fixed", "updated")],
}


def entries():
    for filename in ("README.md", "EMBODIED.md", "PROTOCOL.md", "PAPER.md", "GRID.md",
                     "MATCHED.md", "FOLLOWUP.md", "MECHANISM.md", "TUNING.md", "FINAL.md", "CROSSCHECK.md", "RETEST.md",
                     "DIAGNOSIS.md", "REPEAT.md", "GAP.md",
                     "studio_theme.py", ".gitignore", ".gitattributes", "LICENSE", "CITATION.cff"):
        yield ROOT / filename
    for directory in ("embodied", "robotics", "tests", "research"):
        yield from (ROOT / directory).glob("*.py")
    yield ROOT / "embodied/requirements.txt"
    for pattern in ("*.md", "paper.pdf", "paper.tex", "demo.mp4", "requirements-media.txt", "environment.txt", "contrasts.csv", "figures/*.png",
                    "figures/*.svg", "figures/*.pdf", "figures/*.csv", "figures/*.md", "screens/*.png"):
        yield from (ROOT / "research").glob(pattern)
    yield ROOT / "plans/replay.html"
    for name in ("BUDGET-STUDY.md", "SCALE-STUDY.md", "studio-preview.png"):
        yield RESULTS / name
    for campaign in (*GRID, "ablations", "replication", "budget-84", "budget-168",
                     "embodied-pilot", "embodied-replication", "mujoco-validation", "mujoco-replication",
                     "transfer-validation", "followup", "matched-training",
                     "matched-training-dev", "matched-training-dev2"):
        base = RESULTS / campaign
        for file in base.glob("*"):
            if file.suffix in {".md", ".csv", ".json", ".xml", ".png", ".pt", ".jsonl"}:
                yield file
        for run in GRID.get(campaign, []):
            for artifact in ("demo.json", "episodes.jsonl", "lineage.json", "memory.json",
                             "policy.json", "summary.json"):
                yield base / "runs" / run / artifact
    for study in ("mechanism", "tuning", "final", "crosscheck", "masked-transfer", "retest", "diagnosis", "repeat", "gap"):
        for name in ("REPORT.md", "seeds.csv", "contrasts.json", "choice.json", "manifest.json"):
            if name != ("contrasts.json" if study == "tuning" else "choice.json"):
                yield RESULTS / study / name
    yield RESULTS / "gap/reverse.csv"
    yield from (RESULTS / "mechanism/frozen").glob("*")
    for regime in ("lifelong", "primitive", "reset", "frozen-prior"):
        for seed in range(20, 25):
            for artifact in ("summary.json", "evaluation.json", "replays.json", "final.pt"):
                yield RESULTS / "embodied-replication" / f"{regime}_s{seed}" / artifact
    yield RESULTS / "embodied-pilot/lifelong_s00/replays.json"
    for pattern in ("*.json", "worlds/*.wbt", "controllers/*/*.py"):
        yield from (RESULTS / "webots-project").glob(pattern)


def build(dest):
    paths = sorted(set(entries()))
    included = set(paths)
    for path in paths:
        if not path.is_file() or path.resolve() != path or not path.is_relative_to(ROOT):
            raise ValueError(f"Missing or redirected source file: {path}")
        if path.suffix == ".md" and path.parent.name != "frozen":  # Frozen originals keep links relative to the root.
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
                if link.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                if (path.parent / link.split("#")[0]).resolve() not in included:
                    raise ValueError(f"Unpackaged reference in {path.name}: {link}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / dest.name
        write_archive(staged, paths)
        staged.replace(dest)
    print(f"{dest} ({len(paths)} files + SHA256SUMS, {dest.stat().st_size / 1e6:.1f} MB)")


def write_archive(dest, paths):
    hashes = []
    with ZipFile(dest, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for path in paths:
            name = path.relative_to(ROOT).as_posix()
            data = path.read_bytes()
            archive.writestr("Telos-I/" + name, data)
            hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        archive.writestr("Telos-I/SHA256SUMS", "".join(hashes))
    with ZipFile(dest) as archive:
        error = archive.testzip()
        if error:
            raise ValueError(f"Archive checksum failed for {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/Telos-I.zip")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("Output must be a .zip file.")
    build(args.output)
