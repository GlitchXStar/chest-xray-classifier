"""Per-epoch CSV/JSON logging for experiments."""
from __future__ import annotations

import csv
import json
import logging
import sys
from pathlib import Path


def get_logger(name: str = "cxr", log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


class EpochLogger:
    """Appends one row per epoch to history.csv and keeps history.json in sync.

    Re-opening an existing run (resume) keeps earlier rows.
    """

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.run_dir / "history.json"
        self.csv_path = self.run_dir / "history.csv"
        self.rows: list[dict] = []
        if self.json_path.exists():
            self.rows = json.loads(self.json_path.read_text(encoding="utf-8"))

    def truncate(self, last_epoch: int) -> None:
        """Drop rows after last_epoch (used when resuming from an older checkpoint)."""
        self.rows = [r for r in self.rows if r["epoch"] <= last_epoch]
        self._write()

    def log(self, row: dict) -> None:
        self.rows.append(row)
        self._write()

    def _write(self) -> None:
        self.json_path.write_text(json.dumps(self.rows, indent=2), encoding="utf-8")
        if not self.rows:
            return
        keys: list[str] = []
        for r in self.rows:
            keys += [k for k in r if k not in keys]
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.rows)
