"""Tabular outputs for the minimum-surface experiment."""

import csv
from pathlib import Path

import numpy as np

CHECKPOINTS = ("rel01", "rel001", "abs01", "u01", "best", "final")
METHOD_LABELS = {"DNO": "DNO", "Quad": "DRM-GL", "MC": "DRM-MC", "PINN": "PINNtegrate"}


def write_rows(path, fields, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_run(folder, fields, history, curves, reference, settings, records, audits):
    metadata = {**settings, "label": METHOD_LABELS[settings["method"]]}
    np.savetxt(
        folder / "history.csv",
        history,
        delimiter=",",
        header=",".join(fields),
        comments="",
    )
    rows = []
    for label in CHECKPOINTS:
        if label not in records:
            continue
        step = records[label]
        rows.append(
            {
                "checkpoint": label,
                **dict(zip(fields, history[step])),
                "J_fine": audits[label],
            }
        )
        filename = {"best": "best_gap_profile", "final": "final_profile"}.get(
            label, label
        )
        np.savetxt(
            folder / f"{filename}.csv",
            np.column_stack((curves[label][:, 0], *reference, curves[label][:, 1:])),
            delimiter=",",
            header="x,u_exact,du_exact,u_pred,du_pred",
            comments="",
        )
    write_rows(folder / "checkpoints.csv", ("checkpoint", *fields, "J_fine"), rows)
    write_rows(folder / "run.csv", tuple(metadata), [metadata])
