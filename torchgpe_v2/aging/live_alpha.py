"""
Live |alpha(t)|^2 window for a running simulation.

The simulation appends (t, |alpha|^2) to a temporary file; the window is a
separate process that reads this file. So the GUI never blocks the simulation,
closing it does not stop the run, and it stays open once the run has ended.

Simulation side:

    live = LiveAlpha(xlim=(0, 5))                       # ms
    propagate(..., monitor_cavity=live.tap(cavity, t_offset=0.0))
    live.flush()

Window controls:

    xlim boxes  slice to zoom into (ms), press Enter to apply
    follow      once the run passes the right edge, slide the slice along at
                constant width; untick to keep it fixed or to look back
    auto y      rescale y to the data inside the slice
    full        show the whole trace

Zooming / panning with the toolbar also redefines the slice.
"""

import argparse
import atexit
import os
import subprocess
import sys
import tempfile
import time

import numpy as np


# ============================================================
# Simulation side
# ============================================================

class _CavityTap:
    """Stands in for a cavity and reports every get_alpha() call to `live`.

    Everything else is forwarded to the real cavity. Pass it only as
    monitor_cavity, not in the potentials list.
    """

    def __init__(self, cavity, live, t_offset):
        self.__dict__.update(_cavity=cavity, _live=live, _t_offset=t_offset)

    def __getattr__(self, name):
        return getattr(self._cavity, name)

    def __setattr__(self, name, value):
        setattr(self._cavity, name, value)

    def get_alpha(self, psi, time=None):
        alpha = self._cavity.get_alpha(psi, time=time)
        if time is not None:
            self._live.record(self._t_offset + time, alpha)
        return alpha


class LiveAlpha:
    """Opens the window and feeds it. Times are in seconds, xlim in ms."""

    def __init__(self, xlim=None, title="", flush_interval=0.1):
        self.n_recorded = 0
        self._times, self._alphas = [], []
        self._flush_interval = flush_interval
        self._last_flush = time.monotonic()

        fd, self._path = tempfile.mkstemp(prefix="live_alpha_", suffix=".bin")
        self._file = os.fdopen(fd, "wb")
        atexit.register(self.close)

        cmd = [sys.executable, os.path.abspath(__file__), self._path, "--title", title]
        if xlim is not None:
            cmd += ["--xlim", *(f"{x:.12f}" for x in xlim)]

        # Own session: Ctrl-C on the simulation leaves the window open.
        self._viewer = subprocess.Popen(cmd, start_new_session=True)

    def tap(self, cavity, t_offset=0.0):
        return _CavityTap(cavity, self, t_offset)

    def record(self, t, alpha):
        if self._file is None:
            return
        self.n_recorded += 1
        self._times.append(float(t))
        self._alphas.append(alpha.detach())
        if time.monotonic() - self._last_flush > self._flush_interval:
            self.flush()

    def add_trace(self, times, alpha, t_offset=0.0):
        """Add an already computed trace (e.g. from the SO cache)."""
        times, alpha = np.asarray(times), np.asarray(alpha)
        if len(times) and len(times) == len(alpha):
            self._write(times + t_offset, alpha)

    def flush(self):
        self._last_flush = time.monotonic()
        if not self._times:
            return
        import torch

        # Stacked here so the GPU is read once per flush, not once per step.
        times, alpha = np.array(self._times), torch.stack(self._alphas).cpu().numpy()
        self._times, self._alphas = [], []
        self._write(times, alpha)

    def _write(self, times, alpha):
        if self._file is None:
            return
        # Two-mode cavity: alpha is (Nt, n_modes), show the total photon number.
        n_ph = (np.abs(alpha) ** 2).reshape(len(times), -1).sum(axis=1)
        try:
            self._file.write(np.column_stack([times * 1e3, n_ph]).astype("<f8").tobytes())
            self._file.flush()
        except OSError as err:
            print(f"[LIVE] Live plot stopped: {err}", flush=True)
            self._file = None

    def close(self):
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file = None
        # An open window keeps its own handle, so it still has the data.
        if os.path.exists(self._path):
            os.remove(self._path)


# ============================================================
# Window
# ============================================================

def decimate(t, y, max_points=4000):
    """Min/max per bin: keeps spikes visible while drawing few points."""
    k = len(t) // (max_points // 2)
    if k < 2:
        return t, y
    m = (len(t) // k) * k
    yb = y[:m].reshape(-1, k)
    first = np.arange(0, m, k)
    idx = np.sort(np.concatenate([first + yb.argmin(1), first + yb.argmax(1)]))
    idx = np.concatenate([idx, np.arange(m, len(t))])
    return t[idx], y[idx]


class Viewer:
    def __init__(self, path, xlim=None, title="", interval_ms=200):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, TextBox

        self.file = open(path, "rb")
        self.parent = os.getppid()
        self.rest = b""
        self.t = np.empty(0)
        self.y = np.empty(0)
        self.full = xlim is None
        self.mouse_down = False
        self.ended = False

        self.fig, self.ax = plt.subplots(figsize=(10, 5.5))
        self.fig.canvas.manager.set_window_title("live alpha")
        self.fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.25)
        self.line, = self.ax.plot([], [], lw=0.8)
        self.ax.axvline(0, color="gray", ls="--", lw=0.8)
        self.ax.set(xlabel="time since quench (ms)", ylabel=r"$|\alpha|^2$")
        self.ax.set_title(title, fontsize=9, loc="left")
        self.status = self.ax.set_title("waiting for data", fontsize=9, loc="right")
        self.ax.set_xlim(*(xlim or (0, 1)))
        self.last_xlim = self.ax.get_xlim()

        self.box0 = TextBox(self.fig.add_axes([0.17, 0.05, 0.1, 0.06]), "xlim (ms) ")
        self.box1 = TextBox(self.fig.add_axes([0.30, 0.05, 0.1, 0.06]), "– ")
        self.check = CheckButtons(
            self.fig.add_axes([0.45, 0.03, 0.12, 0.1], frameon=False),
            ["follow", "auto y"], [True, True],
        )
        self.button = Button(self.fig.add_axes([0.62, 0.05, 0.08, 0.06]), "full")

        self.shown = ["", ""]
        self.show_xlim()
        self.box0.on_submit(self.on_box)
        self.box1.on_submit(self.on_box)
        self.check.on_clicked(lambda _: self.update())
        self.button.on_clicked(self.on_full)
        self.fig.canvas.mpl_connect("button_press_event", lambda _: self.set_mouse(True))
        self.fig.canvas.mpl_connect("button_release_event", lambda _: self.set_mouse(False))

        self.timer = self.fig.canvas.new_timer(interval=interval_ms)
        self.timer.add_callback(self.tick)
        self.timer.start()

    # ---------------- controls ----------------

    def set_mouse(self, down):
        self.mouse_down = down

    def set_xlim(self, x0, x1):
        self.ax.set_xlim(x0, x1)
        self.last_xlim = self.ax.get_xlim()

    def show_xlim(self):
        """Write the current slice into the boxes, unless one is being edited."""
        if self.box0.capturekeystrokes or self.box1.capturekeystrokes:
            return
        for i, box in enumerate((self.box0, self.box1)):
            text = f"{self.ax.get_xlim()[i]:.4g}"
            if text != box.text:
                box.eventson = False
                box.set_val(text)
                box.eventson = True
            self.shown[i] = text

    def on_box(self, _):
        texts = [self.box0.text, self.box1.text]
        if texts == self.shown:  # clicked in and out without editing
            return
        try:
            x0, x1 = map(float, texts)
        except ValueError:
            return
        if x1 <= x0:  # one edge moved past the other: keep the width
            width = self.ax.get_xlim()[1] - self.ax.get_xlim()[0]
            if texts[0] != self.shown[0]:
                x1 = x0 + width
            else:
                x0 = x1 - width
        self.full = False
        self.set_xlim(x0, x1)
        self.show_xlim()
        self.update()

    def on_full(self, _):
        self.full = True
        self.update()

    # ---------------- data ----------------

    def read(self):
        data = self.rest + self.file.read()
        n = len(data) // 16 * 16
        self.rest = data[n:]
        if n == 0:
            return False
        new = np.frombuffer(data[:n], "<f8").reshape(-1, 2)
        self.t = np.concatenate([self.t, new[:, 0]])
        self.y = np.concatenate([self.y, new[:, 1]])
        return True

    def tick(self):
        # Checked before reading, so the last samples are never missed.
        ended = os.getppid() != self.parent
        new = self.read()
        if ended and not self.ended:
            self.ended = new = True
        moved = not self.mouse_down and self.ax.get_xlim() != self.last_xlim
        if new or moved:
            self.update()
        return True

    def update(self):
        if len(self.t) == 0:
            if self.ended:
                self.status.set_text("simulation ended, no data")
            self.fig.canvas.draw_idle()
            return

        now = self.t[-1]
        follow, auto_y = self.check.get_status()

        if not self.mouse_down:  # do not fight an ongoing zoom / pan
            x0, x1 = self.ax.get_xlim()
            if (x0, x1) != self.last_xlim:  # toolbar zoom / pan
                self.full = False
                self.last_xlim = (x0, x1)
                if follow and x1 < now:  # looking back: stop following
                    follow = False
                    self.check.eventson = False
                    self.check.set_active(0)
                    self.check.eventson = True
            if self.full:
                if now > self.t[0]:
                    self.set_xlim(self.t[0], now)
            elif follow and now > x1:
                self.set_xlim(now - (x1 - x0), now)
            self.show_xlim()

        # t is increasing: one extra point per side so the line reaches the edges.
        x0, x1 = self.ax.get_xlim()
        i0 = max(np.searchsorted(self.t, x0) - 1, 0)
        i1 = np.searchsorted(self.t, x1, side="right") + 1
        t, y = self.t[i0:i1], self.y[i0:i1]
        self.line.set_data(*decimate(t, y))

        inside = y[(t >= x0) & (t <= x1)]
        if auto_y and not self.mouse_down and len(inside):
            lo, hi = inside.min(), inside.max()
            pad = 0.05 * (hi - lo) or 0.05 * abs(hi) or 1.0
            self.ax.set_ylim(lo - pad, hi + pad)

        self.status.set_text(
            f"t = {now:.3f} ms" + ("  (simulation ended)" if self.ended else "")
        )
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--xlim", type=float, nargs=2, default=None)
    parser.add_argument("--title", default="")
    a = parser.parse_args()

    import matplotlib
    import matplotlib.pyplot as plt

    viewer = Viewer(a.path, a.xlim, a.title)
    if matplotlib.get_backend().lower() == "agg":
        sys.exit("[LIVE] No display available: live plot disabled, the simulation continues.")
    plt.show()
