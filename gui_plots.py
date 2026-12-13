"""
PERSON 5 - Plots and export
---------------------------
What is inside (class PlotsMixin, added to App in gui_main.py):
  - _plot_conv ...... convergence curves (GA vs MA vs baselines)
  - _plot_comp ...... bar charts: fitness, makespan, cost (mean +- std)
  - _plot_load ...... busy time of every VM for each method
  - save_plots ...... saves the 3 figures as PNG
  - export_csv ...... saves the results table as CSV

Key ideas to understand:
  1. Convergence: best fitness per generation, averaged over the runs.
  2. Error bars = standard deviation over the runs (GA and MA are random).
  3. VM load shows how balanced the allocation is.

Uses: problem.py (METHODS, COLORS).
"""

import csv
from tkinter import filedialog, messagebox

import numpy as np

from problem import COLORS, METHODS


class PlotsMixin:
    """Methods of App that draw the figures and export results."""

    def _plot_conv(self):
        fig, canvas = self.figs["conv"]
        fig.clear()
        ax = fig.add_subplot(111)
        res = self.results
        for n in ("GA", "MA"):
            ax.plot(res[n]["hist"], label=n, color=COLORS[n], lw=2)
        for n, ls in (("Greedy", "--"), ("Round Robin", ":")):
            ax.axhline(np.mean(res[n]["fit"]), color=COLORS[n], ls=ls, label=n)
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best fitness (lower = better)")
        ax.set_title("Convergence (mean of runs)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        canvas.draw()

    def _plot_comp(self):
        fig, canvas = self.figs["comp"]
        fig.clear()
        res = self.results
        specs = (("Fitness", lambda r: r["fit"]),
                 ("Makespan (s)", lambda r: [m[0] for m in r["m"]]),
                 ("Cost ($)", lambda r: [m[1] for m in r["m"]]))
        for i, (title, get) in enumerate(specs):
            ax = fig.add_subplot(1, 3, i + 1)
            vals = [np.mean(get(res[n])) for n in METHODS]
            errs = [np.std(get(res[n])) for n in METHODS]
            ax.bar(range(len(METHODS)), vals, yerr=errs, capsize=3,
                   color=[COLORS[n] for n in METHODS])
            ax.set_xticks(range(len(METHODS)))
            ax.set_xticklabels(METHODS, rotation=45, ha="right")
            ax.set_title(title)
            ax.grid(alpha=0.3, axis="y")
        fig.suptitle("GA & MA vs baselines (mean \u00b1 std)")
        fig.tight_layout()
        canvas.draw()

    def _plot_load(self):
        fig, canvas = self.figs["load"]
        fig.clear()
        ax = fig.add_subplot(111)
        names = ["Round Robin", "Greedy", "GA", "MA"]
        n_vms = len(self.results["GA"]["busy"])
        w = 0.2
        x = np.arange(n_vms)
        for i, n in enumerate(names):
            ax.bar(x + i * w, self.results[n]["busy"], w, label=n, color=COLORS[n])
        ax.set_xticks(x + 1.5 * w)
        ax.set_xticklabels([f"VM{i}" for i in range(n_vms)])
        ax.set_ylabel("Busy time (s)")
        ax.set_title("Load per VM (best solution of each method)")
        ax.legend()
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout()
        canvas.draw()

    # ---------------------------- export ----------------------------
    def save_plots(self):
        if self.results is None:
            messagebox.showinfo("Nothing to save", "Run a comparison first.")
            return
        folder = filedialog.askdirectory(title="Choose a folder for the plots")
        if not folder:
            return
        for key, name in (("conv", "convergence"), ("comp", "comparison"), ("load", "vm_load")):
            self.figs[key][0].savefig(f"{folder}/{name}.png", dpi=150)
        messagebox.showinfo("Saved", f"Plots saved in:\n{folder}")

    def export_csv(self):
        if self.results is None:
            messagebox.showinfo("Nothing to export", "Run a comparison first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Method", "Fitness mean", "Fitness std", "Makespan", "Cost",
                        "Load std", "Time (s)"])
            for n in METHODS:
                r = self.results[n]
                m = np.mean(r["m"], axis=0)
                w.writerow([n, np.mean(r["fit"]), np.std(r["fit"]), m[0], m[1], m[2],
                            np.mean(r["time"])])
        messagebox.showinfo("Saved", f"Results saved to:\n{path}")
