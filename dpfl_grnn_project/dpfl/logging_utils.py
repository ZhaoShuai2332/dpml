"""Lightweight CSV / JSON / file logger used by every experiment script."""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional


class CSVLogger:
    """Append-only CSV logger.

    The first call defines the header. Subsequent calls with new keys raise.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._keys: Optional[List[str]] = None
        self._fh = None

    def log(self, row: Dict[str, Any]) -> None:
        if self._fh is None:
            self._keys = list(row.keys())
            self._fh = open(self.path, "w", newline="")
            self._writer = csv.DictWriter(self._fh, fieldnames=self._keys)
            self._writer.writeheader()
        else:
            # Allow missing keys (write empty), reject brand-new keys.
            for k in row.keys():
                if k not in self._keys:
                    raise KeyError(f"CSVLogger: key '{k}' not in initial header")
            row = {k: row.get(k, "") for k in self._keys}
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def save_json(obj: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def setup_logger(log_path: str, name: str = "dpfl") -> logging.Logger:
    """Create a logger that writes to both stdout and a file."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    logger.propagate = False
    return logger


__all__ = ["CSVLogger", "save_json", "setup_logger"]
