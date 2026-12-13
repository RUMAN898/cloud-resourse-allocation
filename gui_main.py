"""
PERSON 3 - Main window: parameters panel + application entry point
-------------------------------------------------------------------
What is inside:
  - App ............. the window class (it combines the three GUI parts listed below)
  - PARAMS .......... the parameters shown on the left (label, key, default, type, min, max)
  - __init__ ........ creates the window, the queue and the stop flag
  - _build_left ..... the left panel (inputs, weight slider, buttons, progress bar)
  - _on_w ........... updates the "Time / Cost" weight label
  - _pick_dataset ... choose a real workload log (SWF, .swf or .swf.gz); _use_synthetic goes back
                      to the random data
  - _close .......... stops any running experiment and closes the window

The App class is assembled from 3 mixins written in other files:
  gui_control.py (Person 6) -> read inputs, start / stop, thread, queue
  gui_tabs.py    (Person 4) -> right side tabs + results tables
  gui_plots.py   (Person 5) -> figures + save / export

RUN THE WHOLE PROJECT FROM HERE:   python gui_main.py
Needs: numpy, matplotlib (pip install numpy matplotlib); tkinter (Linux: sudo apt install python3-tk)
"""

import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from gui_control import ControlMixin
from gui_plots import PlotsMixin
from gui_tabs import TabsMixin


class App(ControlMixin, TabsMixin, PlotsMixin):
    PARAMS = [  # label, key, default, type, min, max
        ("Number of tasks", "tasks", 100, int, 2, 5000),
        ("Number of VMs", "vms", 10, int, 2, 200),
        ("Random seed", "seed", 42, int, 0, 10 ** 9),
        ("Population size", "pop", 60, int, 4, 1000),
        ("Generations", "gens", 100, int, 1, 5000),
        ("Crossover rate", "cx", 0.9, float, 0, 1),
        ("Mutation rate", "mut", 0.05, float, 0, 1),
        ("Tournament size", "k", 3, int, 2, 20),
        ("Elite count", "elite", 2, int, 0, 20),
        ("MA: local search steps", "ls_steps", 20, int, 1, 1000),
        ("MA: individuals improved", "ls_top", 5, int, 1, 100),
        ("Runs per algorithm", "runs", 5, int, 1, 50),
    ]

    def __init__(self, root):
        self.root = root
        root.title("Cloud Resource Allocation - GA vs MA")
        root.geometry("1250x760")
        self.q = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = None
        self.results = None
        self.problem = None
        self.swf_path = None          # path of the chosen SWF dataset (None = synthetic data)
        self.vars = {}
        self._build_left()
        self._build_right()
        root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(100, self._poll)

    # ---------------------------- layout ----------------------------
    def _build_left(self):
        left = ttk.LabelFrame(self.root, text=" Parameters ", padding=10)
        left.pack(side="left", fill="y", padx=8, pady=8)
        for i, (label, key, default, *_rest) in enumerate(self.PARAMS):
            ttk.Label(left, text=label).grid(row=i, column=0, sticky="w", pady=2)
            v = tk.StringVar(value=str(default))
            self.vars[key] = v
            ttk.Entry(left, textvariable=v, width=9).grid(row=i, column=1, pady=2, padx=(8, 0))

        n = len(self.PARAMS)
        ttk.Label(left, text="Objective weights").grid(row=n, column=0, columnspan=2,
                                                       sticky="w", pady=(10, 0))
        self.w_var = tk.DoubleVar(value=0.5)
        ttk.Scale(left, from_=0, to=1, variable=self.w_var, command=self._on_w
                  ).grid(row=n + 1, column=0, columnspan=2, sticky="ew")
        self.w_label = ttk.Label(left, text="Time 0.50  |  Cost 0.50")
        self.w_label.grid(row=n + 2, column=0, columnspan=2)

        ttk.Label(left, text="Dataset").grid(row=n + 3, column=0, columnspan=2,
                                             sticky="w", pady=(10, 0))
        self.ds_label = ttk.Label(left, text="Synthetic (random)", wraplength=220)
        self.ds_label.grid(row=n + 4, column=0, columnspan=2, sticky="w")
        ttk.Button(left, text="Load SWF file...", command=self._pick_dataset
                   ).grid(row=n + 5, column=0, sticky="ew", pady=2)
        ttk.Button(left, text="Use synthetic", command=self._use_synthetic
                   ).grid(row=n + 5, column=1, sticky="ew", pady=2, padx=(8, 0))

        self.run_btn = ttk.Button(left, text="Run Comparison", command=self.start)
        self.run_btn.grid(row=n + 6, column=0, columnspan=2, sticky="ew", pady=(14, 2))
        self.stop_btn = ttk.Button(left, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.grid(row=n + 7, column=0, columnspan=2, sticky="ew", pady=2)
        ttk.Button(left, text="Save plots (PNG)", command=self.save_plots
                   ).grid(row=n + 8, column=0, columnspan=2, sticky="ew", pady=2)
        ttk.Button(left, text="Export results (CSV)", command=self.export_csv
                   ).grid(row=n + 9, column=0, columnspan=2, sticky="ew", pady=2)

        self.progress = ttk.Progressbar(left, mode="determinate", maximum=100)
        self.progress.grid(row=n + 10, column=0, columnspan=2, sticky="ew", pady=(12, 2))
        self.status = ttk.Label(left, text="Ready", wraplength=220)
        self.status.grid(row=n + 11, column=0, columnspan=2, sticky="w")

    def _pick_dataset(self):
        path = filedialog.askopenfilename(
            title="Choose a workload log (Standard Workload Format)",
            filetypes=[("SWF logs", "*.swf *.swf.gz *.gz"), ("All files", "*.*")])
        if path:
            self.swf_path = path
            self.ds_label.config(text=os.path.basename(path))

    def _use_synthetic(self):
        self.swf_path = None
        self.ds_label.config(text="Synthetic (random)")

    def _on_w(self, _=None):
        w = self.w_var.get()
        self.w_label.config(text=f"Time {w:.2f}  |  Cost {1 - w:.2f}")

    def _close(self):
        self.stop_event.set()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
