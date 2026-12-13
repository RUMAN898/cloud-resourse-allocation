"""
PERSON 1 - Problem model + experiment runner
--------------------------------------------
What is inside:
  - METHODS / COLORS ..... the 5 compared methods and their plot colours
  - load_swf ............. reads task lengths from a real workload log (Standard Workload Format)
  - Problem .............. the cloud model: tasks, VMs, makespan, cost, fitness
  - run_all .............. runs Random, Round Robin, Greedy, GA and MA, then packs the results

Key ideas to understand:
  1. Chromosome = a list; gene i = index of the VM that runs task i.
  2. makespan = finishing time of the busiest VM; cost = sum(busy time * VM price per second).
  3. fitness = w_time * makespan/ref + w_cost * cost/ref   (lower is better,
     ref = average of 50 random allocations, used only to normalise the two objectives).
  4. GA and MA are random, so run_all repeats each one `runs` times and keeps all results.
  5. run_all talks to the GUI through the queue q: ("log", text) and ("progress", percent, text).

Uses: algorithms.py.     Used by: gui_control.py, gui_tabs.py, gui_plots.py
The whole app starts from gui_main.py  ->  python gui_main.py
"""

import gzip
import random
import time

import numpy as np

from algorithms import evolve, greedy, round_robin

METHODS = ["Random", "Round Robin", "Greedy", "GA", "MA"]
COLORS = {"Random": "#9e9e9e", "Round Robin": "#f4a261", "Greedy": "#2a9d8f",
          "GA": "#457b9d", "MA": "#e63946"}


# ============================ Real dataset (SWF) =============================
REF_MIPS = 1000   # speed of the reference processor used to turn a run time (s) into MI


def load_swf(path, n_tasks, seed, ref_mips=REF_MIPS):
    """Read task lengths (MI) from a Standard Workload Format log (.swf or .swf.gz).
    Field 4 of every job line is the run time in seconds; length (MI) = run time * ref_mips.
    Jobs with run time <= 0 are skipped. If the log has more than n_tasks valid jobs,
    n_tasks of them are chosen at random (reproducible with the seed)."""
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    runtimes = []
    with opener(path, "rt", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(";"):          # comments / header
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                run = float(parts[3])
            except ValueError:
                continue
            if run > 0:
                runtimes.append(run)
    if not runtimes:
        raise ValueError("No valid jobs (run time > 0) were found in this file.")
    if n_tasks < len(runtimes):
        runtimes = random.Random(seed).sample(runtimes, n_tasks)
    return [r * ref_mips for r in runtimes]


# =============================== Problem model ===============================
class Problem:
    def __init__(self, n_tasks, n_vms, seed, w_time, lengths=None, source=None):
        rng = np.random.default_rng(seed)
        if lengths is None:                                   # synthetic workload
            lengths = rng.integers(1000, 20000, n_tasks).astype(float)   # MI
        else:                                                 # real workload (SWF log)
            lengths = np.asarray(lengths, dtype=float)
            n_tasks = len(lengths)
        self.source = source or "Synthetic (random)"
        self.n_tasks, self.n_vms = n_tasks, n_vms
        self.lengths = lengths
        self.speeds = rng.integers(500, 3000, n_vms).astype(float)        # MIPS
        self.costs = self.speeds / 1000.0 * rng.uniform(0.8, 1.2, n_vms)  # $/sec
        self.w_time, self.w_cost = w_time, 1.0 - w_time
        r = random.Random(seed)
        ref = [self._raw(self.random_solution(r)) for _ in range(50)]
        self.ref_makespan = float(np.mean([x[0] for x in ref]))
        self.ref_cost = float(np.mean([x[1] for x in ref]))

    def random_solution(self, rng=random):
        return [rng.randrange(self.n_vms) for _ in range(self.n_tasks)]

    def busy(self, sol):
        load = np.bincount(sol, weights=self.lengths, minlength=self.n_vms)
        return load / self.speeds                      # seconds each VM works

    def _raw(self, sol):
        b = self.busy(sol)
        return float(b.max()), float((b * self.costs).sum())

    def metrics(self, sol):
        b = self.busy(sol)
        return float(b.max()), float((b * self.costs).sum()), float(b.std())

    def fitness(self, sol):
        m, c = self._raw(sol)
        return self.w_time * m / self.ref_makespan + self.w_cost * c / self.ref_cost


# ============================== Experiment runner ============================
def run_all(p, cfg, stop_event, q):
    """Runs every method; sends progress messages to the GUI through the queue."""
    runs = cfg["runs"]
    total = 2 * runs
    done = 0
    results = {}

    def pack(sols, times, hists=None):
        ms = [p.metrics(s) for s in sols]
        fits = [p.fitness(s) for s in sols]
        bi = int(np.argmin(fits))
        return {"fit": fits, "m": ms, "time": times,
                "hist": None if hists is None else np.mean(hists, axis=0),
                "busy": p.busy(sols[bi]), "best": sols[bi]}

    rng = random.Random(cfg["seed"])
    results["Random"] = pack([p.random_solution(rng) for _ in range(runs)], [0.0])
    results["Round Robin"] = pack([round_robin(p)], [0.0])
    results["Greedy"] = pack([greedy(p)], [0.0])
    q.put(("log", "Baselines done (Random, Round Robin, Greedy)."))

    for name, mem in (("GA", False), ("MA", True)):
        sols, times, hists = [], [], []
        for r in range(runs):
            random.seed(cfg["seed"] + r)
            t0 = time.time()
            sol, hist = evolve(p, cfg, mem, stop_event)
            times.append(time.time() - t0)
            sols.append(sol)
            hists.append(hist)
            done += 1
            q.put(("progress", 100.0 * done / total, f"{name}: run {r + 1}/{runs}"))
            q.put(("log", f"{name} run {r + 1}/{runs}: fitness={p.fitness(sol):.4f}  "
                          f"time={times[-1]:.2f}s"))
        results[name] = pack(sols, times, hists)
    return results
