"""
Live vortex count + density / phase window for a running simulation.

Works like live_alpha.py: the simulation appends snapshots of psi to a
temporary file, and a separate window process reads them, counts the
vortices and draws. The GUI never blocks the simulation, closing it does
not stop the run, and it stays open once the run has ended.

Simulation side:

    lv = LiveVortex(x_um, mask=None, every_ms=0.1)
    cav = lv.tap(cavity, t_offset=0.0, box_length=lambda t: L(t))   # L in m
    propagate(..., monitor_cavity=cav)
    lv.flush()

The tap can wrap another tap (e.g. LiveAlpha's), so both windows can run.

Vortex counting (same as the offline analysis):
    (the window also shows the count after a 5-frame median, which removes
    pairs that live for only 1-2 frames, as in the offline analysis)
    1. smooth psi with a Gaussian of width sigma (default 0.39 um, one
       lattice site), so the lattice structure is not counted as vortices;
    2. phase winding around every grid plaquette, rounded to 2 pi;
    3. count |winding| over plaquettes inside the mask (centred box).

Mask: Lx x Ly in um. Default "auto": 65 % of the current box length in
both directions, so it follows the compression.

Window controls:
    mask x / y   mask size in um, or "auto"; Enter recounts every frame
    live         show the latest frame; untick and use the slider to look back
    fit box      zoom the images to the current box
    raw phase    show the phase of psi instead of the smoothed psi
"""

import argparse
import atexit
import os
import subprocess
import sys
import tempfile

import numpy as np


HEADER = 3  # float64: time since quench (ms), box length (um), unused


# ============================================================
# Simulation side
# ============================================================

class _PsiTap:
    """Stands in for a cavity, sends psi to `live` at get_alpha() calls."""

    def __init__(self, cavity, live, t_offset, box_length):
        self.__dict__.update(_cavity=cavity, _live=live,
                             _t_offset=t_offset, _box_length=box_length)

    def __getattr__(self, name):
        return getattr(self._cavity, name)

    def __setattr__(self, name, value):
        setattr(self._cavity, name, value)

    def get_alpha(self, psi, time=None):
        alpha = self._cavity.get_alpha(psi, time=time)
        if time is not None:
            self._live.record(self._t_offset + time, psi,
                              self._box_length(time))
        return alpha


class LiveVortex:
    """Opens the window and feeds it.

    x_um      grid coordinates (um), same along x and y
    mask      (Lx, Ly) in um, or None for 65 % of the current box length
    every_ms  time between snapshots (ms of simulated time)
    sigma_um  smoothing width before counting
    """

    def __init__(self, x_um, mask=None, every_ms=0.1, sigma_um=0.39,
                 mask_fraction=0.65, title=""):
        self.n_recorded = 0
        self.n_grid = len(x_um)
        self._every = every_ms * 1e-3
        self._next = -np.inf

        fd, self._path = tempfile.mkstemp(prefix="live_vortex_", suffix=".bin")
        self._file = os.fdopen(fd, "wb")
        atexit.register(self.close)

        cmd = [sys.executable, os.path.abspath(__file__), self._path,
               "--x0", f"{x_um[0]:.12g}", "--x1", f"{x_um[-1]:.12g}",
               "--n", str(self.n_grid), "--sigma", f"{sigma_um:g}",
               "--fraction", f"{mask_fraction:g}", "--title", title]
        if mask is not None:
            cmd += ["--mask", *(f"{m:g}" for m in mask)]
        self._viewer = subprocess.Popen(cmd, start_new_session=True)

    def tap(self, cavity, t_offset=0.0, box_length=lambda t: np.nan):
        """box_length(t) in m, t = time within this propagation."""
        return _PsiTap(cavity, self, t_offset, box_length)

    def record(self, t, psi, box_length):
        if self._file is None or t < self._next - 1e-12:
            return
        # Snap to the grid of snapshot times so stages line up.
        self._next = (np.floor(t / self._every + 1e-6) + 1) * self._every
        a = psi.detach()
        if a.ndim > 2:
            a = a.reshape(a.shape[-2:])
        a = a.cpu().numpy().astype(np.complex64)
        if a.shape != (self.n_grid, self.n_grid):
            print(f"[LIVE] Vortex window: unexpected psi shape {a.shape}, "
                  "stopped.", flush=True)
            self._file = None
            return
        head = np.array([t * 1e3, box_length * 1e6, 0.0], "<f8")
        try:
            self._file.write(head.tobytes() + a.astype("<c8").tobytes())
            self._file.flush()
            self.n_recorded += 1
        except OSError as err:
            print(f"[LIVE] Vortex window stopped: {err}", flush=True)
            self._file = None

    def flush(self):
        if self._file is not None:
            self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None
        # An open window keeps its own handle, so it still has the data.
        if os.path.exists(self._path):
            os.remove(self._path)


# ============================================================
# Counting (window side; numpy / scipy only)
# ============================================================

def smooth(psi, sigma_px):
    from scipy.ndimage import gaussian_filter
    return (gaussian_filter(psi.real, sigma_px)
            + 1j * gaussian_filter(psi.imag, sigma_px))


def winding(psi):
    """Phase winding (integer) around each plaquette, shape (N-1, N-1)."""
    p = np.angle(psi)
    w = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    a = (w(p[1:, :-1] - p[:-1, :-1]) + w(p[1:, 1:] - p[1:, :-1])
         + w(p[:-1, 1:] - p[1:, 1:]) + w(p[:-1, :-1] - p[:-1, 1:]))
    return np.rint(a / (2 * np.pi)).astype(int)


# ============================================================
# Window
# ============================================================

class Viewer:
    def __init__(self, path, x0, x1, n, sigma, fraction, mask, title,
                 interval_ms=300):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        from matplotlib.widgets import CheckButtons, Slider, TextBox

        self.file = open(path, "rb")
        self.parent = os.getppid()
        self.n = n
        self.frame_bytes = HEADER * 8 + n * n * 8
        self.x = np.linspace(x0, x1, n)
        self.dx = self.x[1] - self.x[0]
        self.xc = self.x[:-1] + self.dx / 2  # plaquette centres
        self.sigma_px = sigma / self.dx
        self.fraction = fraction
        self.mask = list(mask) if mask is not None else [None, None]
        self.rest = b""
        self.offsets = []           # byte offset of each frame in the file
        self.t, self.L, self.count = [], [], []
        self.shown = -1
        self.ended = False

        self.fig = plt.figure(figsize=(14, 8))
        self.fig.canvas.manager.set_window_title("live vortices")
        g = self.fig.add_gridspec(2, 2, height_ratios=[2.2, 1],
                                  left=0.06, right=0.97, top=0.92,
                                  bottom=0.2, hspace=0.3, wspace=0.15)
        self.ax_d = self.fig.add_subplot(g[0, 0])
        self.ax_p = self.fig.add_subplot(g[0, 1], sharex=self.ax_d,
                                         sharey=self.ax_d)
        self.ax_c = self.fig.add_subplot(g[1, :])
        ext = (x0 - self.dx / 2, x1 + self.dx / 2) * 2
        z = np.zeros((n, n))
        # psi[i, j]: i is x, j is y -> transpose for imshow.
        self.im_d = self.ax_d.imshow(z, extent=ext, origin="lower",
                                     cmap="viridis")
        self.im_p = self.ax_p.imshow(z, extent=ext, origin="lower",
                                     cmap="twilight", vmin=-np.pi, vmax=np.pi)
        self.fig.colorbar(self.im_d, ax=self.ax_d, fraction=0.04,
                          label=r"$|\psi|^2$")
        self.fig.colorbar(self.im_p, ax=self.ax_p, fraction=0.04,
                          label="phase")
        self.plus, = self.ax_p.plot([], [], "o", mfc="none", mec="w", ms=7)
        self.minus, = self.ax_p.plot([], [], "s", mfc="none", mec="k", ms=7)
        self.rects = [Rectangle((0, 0), 0, 0, fill=False, ec="r", lw=1, ls="--")
                      for _ in range(2)]
        for ax, r in zip((self.ax_d, self.ax_p), self.rects):
            ax.add_patch(r)
            ax.set_xlabel("x (um)")
        self.ax_d.set_ylabel("y (um)")
        self.ax_d.set_title("density", fontsize=10)
        self.ax_p.set_title("phase (smoothed); o +1, □ −1", fontsize=10)
        self.line, = self.ax_c.step([], [], where="post", lw=0.8,
                                    color="0.6", label="each frame")
        self.med, = self.ax_c.step([], [], where="post", lw=1.5, color="C0",
                                   label="median of 5 frames")
        self.ax_c.legend(loc="upper right", fontsize=8)
        self.now = self.ax_c.axvline(np.nan, color="r", lw=0.8)
        self.ax_c.axvline(0, color="gray", ls="--", lw=0.8)
        self.ax_c.set(xlabel="time since quench (ms)",
                      ylabel="vortices in mask")
        self.fig.suptitle(title, fontsize=9, x=0.06, ha="left")
        self.status = self.fig.text(0.97, 0.96, "waiting for data",
                                    ha="right", fontsize=9)

        self.box_x = TextBox(self.fig.add_axes([0.1, 0.04, 0.07, 0.05]),
                             "mask x (um) ")
        self.box_y = TextBox(self.fig.add_axes([0.24, 0.04, 0.07, 0.05]),
                             "mask y (um) ")
        for b, m in zip((self.box_x, self.box_y), self.mask):
            b.set_val("auto" if m is None else f"{m:g}")
            b.on_submit(self.on_mask)
        self.check = CheckButtons(
            self.fig.add_axes([0.34, 0.01, 0.12, 0.12], frameon=False),
            ["live", "fit box", "raw phase"], [True, True, False])
        self.check.on_clicked(lambda _: self.draw_frame(force=True))
        self.slider = Slider(self.fig.add_axes([0.53, 0.06, 0.4, 0.03]),
                             "frame", 0, 1, valinit=0, valstep=1)
        self.slider.on_changed(self.on_slider)

        self.timer = self.fig.canvas.new_timer(interval=interval_ms)
        self.timer.add_callback(self.tick)
        self.timer.start()

    # ---------------- data ----------------

    def mask_size(self, L):
        """Mask (Lx, Ly) in um for box length L (um)."""
        out = []
        for m in self.mask:
            if m is None:
                m = self.fraction * (L if np.isfinite(L) else
                                     self.x[-1] - self.x[0])
            out.append(m)
        return out

    def load(self, i):
        self.file.seek(self.offsets[i] + HEADER * 8)
        a = np.frombuffer(self.file.read(self.n * self.n * 8), "<c8")
        self.file.seek(0, os.SEEK_END)
        return a.reshape(self.n, self.n)

    def analyse(self, psi, L):
        c = smooth(psi, self.sigma_px)
        w = winding(c)
        mx, my = self.mask_size(L)
        inside = ((np.abs(self.xc)[:, None] < mx / 2)
                  & (np.abs(self.xc)[None, :] < my / 2))
        return c, w, inside, int(np.abs(w[inside]).sum())

    def read(self):
        pos = self.file.tell()
        data = self.file.read()
        n_new = (len(self.rest) + len(data)) // self.frame_bytes
        if n_new == 0:
            self.rest += data
            return False
        buf = self.rest + data
        start = pos - len(self.rest)
        for k in range(n_new):
            o = k * self.frame_bytes
            head = np.frombuffer(buf[o:o + HEADER * 8], "<f8")
            psi = np.frombuffer(buf[o + HEADER * 8:o + self.frame_bytes],
                                "<c8").reshape(self.n, self.n)
            self.offsets.append(start + o)
            self.t.append(head[0])
            self.L.append(head[1])
            self.count.append(self.analyse(psi, head[1])[3])
        self.rest = buf[n_new * self.frame_bytes:]
        return True

    # ---------------- controls ----------------

    def on_mask(self, _):
        new = []
        for b in (self.box_x, self.box_y):
            s = b.text.strip().lower()
            if s in ("", "auto"):
                new.append(None)
                continue
            try:
                new.append(float(s))
            except ValueError:
                return
        if new == self.mask:
            return
        self.mask = new
        self.status.set_text("recounting...")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        self.count = [self.analyse(self.load(i), self.L[i])[3]
                      for i in range(len(self.t))]
        self.draw_count()
        self.draw_frame(force=True)

    def on_slider(self, val):
        if not self.slider.eventson:
            return
        live = self.check.get_status()[0]
        if live and int(val) != len(self.t) - 1:  # dragging: stop following
            self.check.eventson = False
            self.check.set_active(0)
            self.check.eventson = True
        self.draw_frame(force=True)

    # ---------------- drawing ----------------

    def tick(self):
        ended = os.getppid() != self.parent
        new = self.read()
        just_ended = ended and not self.ended
        if just_ended:
            self.ended = True
        if new or just_ended:
            self.draw_count()
            self.draw_frame(force=just_ended)
        return True

    def draw_count(self):
        if not self.t:
            return
        t = np.array(self.t)
        from scipy.ndimage import median_filter
        self.line.set_data(t, self.count)
        # Centred, so its last 2 frames are provisional. Short pairs that
        # live for 1-2 frames (0.1-0.2 ms) are removed.
        self.med.set_data(t, median_filter(np.array(self.count), 5,
                                           mode="nearest"))
        lo, hi = t[0], t[-1]
        self.ax_c.set_xlim(lo, hi if hi > lo else lo + 1e-3)
        self.ax_c.set_ylim(-0.5, max(self.count) + 0.5)
        self.slider.valmax = max(len(t) - 1, 1)
        self.slider.ax.set_xlim(0, self.slider.valmax)

    def draw_frame(self, force=False):
        if not self.t:
            if self.ended:
                self.status.set_text("simulation ended, no data")
                self.fig.canvas.draw_idle()
            return
        live, fit, raw = self.check.get_status()
        if live:
            i = len(self.t) - 1
            self.slider.eventson = False
            self.slider.set_val(i)
            self.slider.eventson = True
        else:
            i = min(int(self.slider.val), len(self.t) - 1)
        if i == self.shown and not force:
            return
        self.shown = i

        psi = self.load(i)
        L = self.L[i]
        c, w, inside, count = self.analyse(psi, L)
        d = np.abs(psi) ** 2
        self.im_d.set_data(d.T)
        self.im_d.set_clim(0, d.max() or 1)
        ref = c[self.n // 2, self.n // 2]  # remove the global phase
        ph = np.angle((psi if raw else c) * np.exp(-1j * np.angle(ref)))
        self.im_p.set_data(ph.T)
        for sign, mk in ((1, self.plus), (-1, self.minus)):
            ii, jj = np.nonzero((w == sign) & inside)
            mk.set_data(self.xc[ii], self.xc[jj])
        mx, my = self.mask_size(L)
        for r in self.rects:
            r.set_bounds(-mx / 2, -my / 2, mx, my)
        if fit:
            h = 0.6 * (L if np.isfinite(L) else self.x[-1] - self.x[0])
            self.ax_d.set_xlim(-h, h)
            self.ax_d.set_ylim(-h, h)
        self.ax_p.set_title(
            ("phase (raw)" if raw else "phase (smoothed)")
            + "; o +1, □ −1", fontsize=10)
        self.now.set_xdata([self.t[i]] * 2)
        self.status.set_text(
            f"t = {self.t[i]:.3f} ms, box {L:.2f} um, mask {mx:.2f} x "
            f"{my:.2f} um, {count} vortices"
            + ("  (simulation ended)" if self.ended else ""))
        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--x0", type=float, required=True)
    parser.add_argument("--x1", type=float, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--sigma", type=float, default=0.39)
    parser.add_argument("--fraction", type=float, default=0.65)
    parser.add_argument("--mask", type=float, nargs=2, default=None)
    parser.add_argument("--title", default="")
    a = parser.parse_args()

    import matplotlib
    import matplotlib.pyplot as plt

    viewer = Viewer(a.path, a.x0, a.x1, a.n, a.sigma, a.fraction, a.mask,
                    a.title)
    if matplotlib.get_backend().lower() == "agg":
        sys.exit("[LIVE] No display available: vortex window disabled, "
                 "the simulation continues.")
    plt.show()
