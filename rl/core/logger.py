# rl/core/logger.py
import numpy as np
import csv
from pathlib import Path
from typing import Dict, Any


class Logger:
    def __init__(self, output_dir: Path, metadata: Dict[str, Any]):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata
        self.data = {}

    def log_scalar(self, name: str, values):
        self.data[name] = np.asarray(values)

    def save(self):
        # Save numeric data
        np.savez(self.output_dir / "metrics.npz", **self.data)

        # Save metadata
        with open(self.output_dir / "metadata.txt", "w") as f:
            for k, v in self.metadata.items():
                f.write(f"{k}: {v}\n")

        # Save CSVs
        for name, values in self.data.items():
            csv_path = self.output_dir / f"{name}.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([name])
                for v in values:
                    writer.writerow([v])
