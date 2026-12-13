"""
PERSON 6 - Controller: input validation, background thread, queue
-----------------------------------------------------------------
What is inside (class ControlMixin, added to App in gui_main.py):
  - read_cfg ....... reads and validates the parameters typed by the user (+ chosen dataset file)
  - start / stop ... start or stop an experiment
  - _worker ........ runs the experiment in a separate thread (so the window never freezes);
                     loads the SWF dataset first when one was chosen
  - _poll .......... checks the queue every 100 ms and updates the window
  - _finish, _log

Key idea to understand: the thread never touches the window directly. It sends messages
through a queue ("log", "progress", "problem", "done", "stopped", "error") and _poll,
running in the GUI thread, shows them.

Uses: problem.py (Problem, run_all), algorithms.py (Stopped).
"""

import os
import queue
import threading
from tkinter import messagebox

from algorithms import Stopped
from problem import Problem, load_swf, run_all


class ControlMixin:
    """Methods of App that control the experiment."""

    # ---------------------------- actions ----------------------------
    def read_cfg(self):
        cfg = {}
        for label, key, _d, typ, lo, hi in self.PARAMS:
            try:
                val = typ(self.vars[key].get())
            except ValueError:
                raise ValueError(f"'{label}' must be a valid {typ.__name__}.")
            if not lo <= val <= hi:
                raise ValueError(f"'{label}' must be between {lo} and {hi}.")
            cfg[key] = val
        if cfg["elite"] >= cfg["pop"]:
            raise ValueError("Elite count must be smaller than population size.")
        cfg["w_time"] = float(self.w_var.get())
        cfg["swf_path"] = self.swf_path          # None = synthetic data
        return cfg

    def start(self):
        try:
            cfg = self.read_cfg()
        except ValueError as e:
            messagebox.showerror("Invalid input", str(e))
            return
        self.stop_event.clear()
        self.run_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.progress["value"] = 0
        self.status.config(text="Running...")
        self._log(f"--- New run: {cfg['tasks']} tasks, {cfg['vms']} VMs, "
                  f"{cfg['runs']} runs per algorithm ---")
        self.thread = threading.Thread(target=self._worker, args=(cfg,), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.status.config(text="Stopping...")

    def _worker(self, cfg):
        try:
            lengths, source = None, None
            if cfg["swf_path"]:                       # real workload from an SWF log
                lengths = load_swf(cfg["swf_path"], cfg["tasks"], cfg["seed"])
                source = os.path.basename(cfg["swf_path"])
                self.q.put(("log", f"Dataset {source}: using {len(lengths)} jobs as tasks."))
            p = Problem(cfg["tasks"], cfg["vms"], cfg["seed"], cfg["w_time"], lengths, source)
            self.q.put(("problem", p))
            res = run_all(p, cfg, self.stop_event, self.q)
            self.q.put(("done", p, res, cfg))
        except Stopped:
            self.q.put(("stopped",))
        except Exception as e:  # show any unexpected error in the GUI
            self.q.put(("error", repr(e)))

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self._log(msg[1])
                elif kind == "progress":
                    self.progress["value"] = msg[1]
                    self.status.config(text=msg[2])
                elif kind == "problem":
                    self._show_problem(msg[1])
                elif kind == "done":
                    self._finish()
                    self.problem, self.results, self.cfg = msg[1], msg[2], msg[3]
                    self._show_results()
                    self.status.config(text="Done")
                    self.progress["value"] = 100
                elif kind == "stopped":
                    self._finish()
                    self.status.config(text="Stopped")
                    self._log("Run stopped by user.")
                elif kind == "error":
                    self._finish()
                    self.status.config(text="Error")
                    messagebox.showerror("Error", msg[1])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _finish(self):
        self.run_btn.config(state="normal")
        self.stop_btn.config(state="disabled")

    def _log(self, text):
        self.log.config(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.config(state="disabled")
