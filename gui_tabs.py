"""
PERSON 4 - Right side of the window: tabs and result tables
-----------------------------------------------------------
What is inside (class TabsMixin, added to App in gui_main.py):
  - _build_right ...... creates the tabs: Results, Convergence, Comparison, VM Load, Problem, Log
  - _show_problem ..... fills the Problem tab (task statistics + VM table)
  - _show_results ..... fills the Results table + summary text, then calls the plot methods

Key ideas to understand:
  1. ttk.Notebook = tabs; ttk.Treeview = table.
  2. Each plot tab holds a matplotlib Figure inside a Tk canvas (FigureCanvasTkAgg).
  3. The summary compares the mean fitness of the methods (best method, MA vs GA, vs Greedy).

Uses: problem.py (METHODS).   Calls _plot_* from gui_plots.py (Person 5).
"""

import tkinter as tk
from tkinter import ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from problem import METHODS


class TabsMixin:
    """Methods of App that build and fill the tabs."""

    def _build_right(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(side="right", fill="both", expand=True, padx=(0, 8), pady=8)

        # Results table
        t = ttk.Frame(self.nb)
        self.nb.add(t, text="Results")
        cols = ("Method", "Fitness (mean)", "Fitness (std)", "Makespan", "Cost",
                "Load std", "Time (s)")
        self.tree = ttk.Treeview(t, columns=cols, show="headings", height=8)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=110, anchor="center")
        self.tree.pack(fill="x", padx=10, pady=10)
        self.summary = tk.Label(t, text="", justify="left", anchor="w", font=("Segoe UI", 11))
        self.summary.pack(fill="x", padx=12)

        # Plot tabs
        self.figs = {}
        for key, title in (("conv", "Convergence"), ("comp", "Comparison"), ("load", "VM Load")):
            f = ttk.Frame(self.nb)
            self.nb.add(f, text=title)
            fig = Figure(figsize=(8, 5), dpi=100)
            canvas = FigureCanvasTkAgg(fig, master=f)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            NavigationToolbar2Tk(canvas, f).update()
            self.figs[key] = (fig, canvas)

        # Problem data
        pf = ttk.Frame(self.nb)
        self.nb.add(pf, text="Problem")
        self.prob_text = tk.Text(pf, height=6, wrap="word")
        self.prob_text.pack(fill="x", padx=10, pady=10)
        self.vm_tree = ttk.Treeview(pf, columns=("VM", "Speed (MIPS)", "Cost ($/s)"),
                                    show="headings")
        for c in ("VM", "Speed (MIPS)", "Cost ($/s)"):
            self.vm_tree.heading(c, text=c)
            self.vm_tree.column(c, width=120, anchor="center")
        self.vm_tree.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        # Log
        lf = ttk.Frame(self.nb)
        self.nb.add(lf, text="Log")
        self.log = tk.Text(lf, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True, padx=10, pady=10)

    # ---------------------------- display ----------------------------
    def _show_problem(self, p):
        self.prob_text.delete("1.0", "end")
        self.prob_text.insert(
            "end",
            f"Dataset: {p.source}\n"
            f"Tasks: {p.n_tasks}   |   VMs: {p.n_vms}\n"
            f"Task length (MI): min {p.lengths.min():.0f}, max {p.lengths.max():.0f}, "
            f"mean {p.lengths.mean():.0f}, total {p.lengths.sum():.0f}\n"
            f"Fitness = {p.w_time:.2f} * makespan/ref + {p.w_cost:.2f} * cost/ref\n"
            f"Reference makespan = {p.ref_makespan:.2f}s, reference cost = {p.ref_cost:.2f}$\n"
            f"Chromosome: list of length {p.n_tasks}; gene i = VM index running task i.")
        self.vm_tree.delete(*self.vm_tree.get_children())
        for i in range(p.n_vms):
            self.vm_tree.insert("", "end", values=(f"VM{i}", f"{p.speeds[i]:.0f}",
                                                   f"{p.costs[i]:.2f}"))

    def _show_results(self):
        res = self.results
        self.tree.delete(*self.tree.get_children())
        for name in METHODS:
            r = res[name]
            m = np.mean(r["m"], axis=0)
            self.tree.insert("", "end", values=(
                name, f"{np.mean(r['fit']):.4f}", f"{np.std(r['fit']):.4f}",
                f"{m[0]:.2f}", f"{m[1]:.2f}", f"{m[2]:.2f}", f"{np.mean(r['time']):.2f}"))

        means = {n: np.mean(res[n]["fit"]) for n in METHODS}
        best = min(means, key=means.get)
        ga, ma = means["GA"], means["MA"]
        imp = 100 * (ga - ma) / ga
        txt = f"Best method: {best} (fitness {means[best]:.4f}).\n"
        txt += f"MA vs GA: {'MA better' if ma < ga else 'GA better'} by {abs(imp):.2f}%.\n"
        txt += f"GA improvement over Greedy: {100 * (means['Greedy'] - ga) / means['Greedy']:.2f}%   |   "
        txt += f"MA improvement over Greedy: {100 * (means['Greedy'] - ma) / means['Greedy']:.2f}%"
        self.summary.config(text=txt)
        self._plot_conv()
        self._plot_comp()
        self._plot_load()
