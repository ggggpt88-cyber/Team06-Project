"""Convert completed runs from the original NPZ/JSON archive to CSV."""

import argparse
import json
from pathlib import Path

from benchmark import reference
from csv_results import save_run
import numpy as np


def convert(source, output, sizes=None):
    runs = []
    for path in sorted(source.glob("N*_*/run.json")):
        settings = json.loads(path.read_text(encoding="utf-8"))
        if sizes is None or settings["n"] in sizes:
            runs.append((path.parent, settings))
    if not runs:
        raise ValueError(f"No matching archived runs in {source}")
    output.mkdir(parents=True, exist_ok=False)
    for source_folder, settings in runs:
        records = settings.pop("checkpoints")
        audits = settings.pop("high_res_area")
        with np.load(source_folder / "history.npz", allow_pickle=False) as data:
            history, fields = data["history"], data["fields"].tolist()
        with np.load(source_folder / "curves.npz", allow_pickle=False) as data:
            curves = {name: data[name] for name in records}
        folder = output / source_folder.name
        folder.mkdir()
        save_run(
            folder,
            fields,
            history,
            curves,
            reference(curves["final"][:, :1]),
            settings,
            records,
            audits,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, nargs="+")
    args = parser.parse_args()
    convert(args.source, args.output, args.n)
