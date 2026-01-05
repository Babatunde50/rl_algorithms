# rl/core/plot.py
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict


class Plotter:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_curves(
        self,
        curves: Dict[str, list],
        xlabel: str,
        ylabel: str,
        title: str,
        filename: str,
    ):
        plt.figure()
        for label, values in curves.items():
            plt.plot(values, label=label)

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(True)

        plt.savefig(self.output_dir / filename, dpi=150)
        plt.close()
