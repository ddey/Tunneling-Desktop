"""
Quantum Tunnelling through a Rectangular Barrier - STANDALONE DESKTOP APP
=========================================================================

Completely self-contained.  Needs ONLY numpy and matplotlib.
No Jupyter, no Voila, no ipywidgets, no IPython, no browser, no ports.

Run with:   python tunneling_app.py
or double-click Run_Tunnelling_DESKTOP.bat

Physics
-------
    Region I   (x < 0)       psi = e^{ikx} + r e^{-ikx}
    Region II  (0 <= x <= a) psi = C e^{kappa x} + D e^{-kappa x}
    Region III (x > a)       psi = t e^{ikx}

The four continuity conditions at x = 0 and x = a are solved as a 4x4
complex linear system, so one code path covers E < V0 and E > V0.
The incident amplitude is 1, so the transmitted amplitude is |t| and the
transmission coefficient is T = |t|^2.

Axes
----
The incident amplitude is fixed at unity, so nothing is ever read off the
upper panel's vertical scale - it is there to show the shape of the wave.
Only two vertical scales are labelled: the energy axis on the right of the
upper panel (which carries both the barrier height V0 and the particle
energy E), and the transmitted amplitude on the left of the lower panel.
"""

from __future__ import annotations

import math
import os
import sys
import traceback

import matplotlib

# --- pick an interactive backend BEFORE importing pyplot ---------------
_BACKEND_OK = False
for _b in ("TkAgg", "QtAgg", "Qt5Agg", "WXAgg"):
    try:
        matplotlib.use(_b)
        _BACKEND_OK = True
        break
    except Exception:
        continue

import matplotlib.pyplot as plt
import matplotlib.ticker as tck
import numpy as np
from matplotlib.widgets import Slider

# ----------------------------------------------------------------------
# Constants - identical to the original lab notebook
# ----------------------------------------------------------------------
HBAR = 1.055
MASS = 9.1 * 1.6
TWO_M_OVER_HBAR2 = 2.0 * MASS / HBAR ** 2

X_MIN, X_MAX = -3.0, 3.0
N_POINTS = 4000
BUFFER = 0.20

E_MIN, E_MAX, E_STEP = 0.001, 2.000, 0.001
V_MIN, V_MAX, V_STEP = 0.001, 2.000, 0.001
A_MIN, A_MAX, A_STEP = 0.010, 1.000, 0.010

INSTRUCTOR = os.environ.get("TUNNELING_INSTRUCTOR", "0") == "1"


# ======================================================================
#  APPEARANCE SETTINGS
#  Edit the numbers below to suit your projector or lab monitors.
#  Nothing else in this file needs to be touched.
# ======================================================================
WINDOW_INCHES = (14.0, 10.0)   # window size (width, height) before maximising
START_MAXIMISED = False         # True = fill the screen on startup

MEASURE_PANEL_SHARE = 0.55     # 0.5 = both panels equal; higher = bigger
                               # measurement panel (the one students read)

# Grid appearance - "graph paper" styling
GRID_MAJOR_COLOUR = "#3d6ea8"  # heavy lines
GRID_MAJOR_WIDTH = 1.00
GRID_MAJOR_ALPHA = 0.75
GRID_MINOR_COLOUR = "#89a8cc"  # fine lines
GRID_MINOR_WIDTH = 0.55
GRID_MINOR_ALPHA = 0.60

MINOR_DIVISIONS = 5            # fine lines between two heavy lines
MAJOR_DIVISIONS = 4            # heavy lines from the axis to the top

CURVE_WIDTH_MAIN = 1.6         # thickness of Re(psi) in the upper panel
CURVE_WIDTH_MEASURE = 2.0      # thickness of the red curve students measure

FONT_SIZE = 12                 # general text
TITLE_SIZE = 15                # panel headings
READOUT_SIZE = 12              # the monospaced line at the bottom

ENERGY_LABEL = "Energy   ($V_0$ and $E$)"    # right-hand axis, upper panel
AMPLITUDE_LABEL = "Amplitude\n(incident wave = 1)"    # left axis, upper panel

LEGEND_ABOVE = True            # legend outside the axes, above the plot
INSTRUCTION = ("Measure |t| from the lower graph, "
               "then the transmission coefficient is  T = |t|^2")

# Linking the two panels.  These make it visible that the red curve in the
# measurement panel IS the transmitted part of the curve in the upper one.
SHOW_AMPLITUDE_AXIS = True     # numbered amplitude scale on the upper panel
COLOUR_TRANSMITTED = True      # draw the transmitted part in the same red
MARK_T_LEVEL = True            # dotted +|t| / -|t| lines in the upper panel
TINT_MEASURED_REGION = True    # shade the stretch the lower panel magnifies
TRANSMITTED_COLOUR = "tab:red"
# ======================================================================


def _apply_grid(ax):
    """Give an axis the graph-paper look defined above."""
    ax.grid(True, which="major", ls="-", color=GRID_MAJOR_COLOUR,
            lw=GRID_MAJOR_WIDTH, alpha=GRID_MAJOR_ALPHA)
    ax.grid(True, which="minor", ls="-", color=GRID_MINOR_COLOUR,
            lw=GRID_MINOR_WIDTH, alpha=GRID_MINOR_ALPHA)
    ax.set_axisbelow(True)



# ======================================================================
#  Physics
# ======================================================================
def wave_numbers(E, V0):
    if abs(V0 - E) < 1.0e-9:
        V0 = E + 1.0e-9
    k = math.sqrt(TWO_M_OVER_HBAR2 * E)
    kappa = np.sqrt(complex(TWO_M_OVER_HBAR2 * (V0 - E)))
    return k, kappa


def solve_coefficients(E, V0, a):
    k, kappa = wave_numbers(E, V0)
    ep, em = np.exp(kappa * a), np.exp(-kappa * a)
    eik = np.exp(1j * k * a)
    M = np.array([
        [-1.0,     1.0,        1.0,         0.0],
        [-1j * k, -kappa,      kappa,       0.0],
        [0.0,      ep,         em,         -eik],
        [0.0,      kappa * ep, -kappa * em, -1j * k * eik],
    ], dtype=complex)
    rhs = np.array([1.0, -1j * k, 0.0, 0.0], dtype=complex)
    r, C, D, t = np.linalg.solve(M, rhs)
    return r, C, D, t, k, kappa


def wavefunction(x, r, C, D, t, k, kappa, a):
    psi = np.zeros_like(x, dtype=complex)
    i1, i2, i3 = x < 0.0, (x >= 0.0) & (x <= a), x > a
    psi[i1] = np.exp(1j * k * x[i1]) + r * np.exp(-1j * k * x[i1])
    psi[i2] = C * np.exp(kappa * x[i2]) + D * np.exp(-kappa * x[i2])
    psi[i3] = t * np.exp(1j * k * x[i3])
    return psi


def transmission_analytical(E, V0, a):
    if abs(V0 - E) < 1.0e-9:
        V0 = E + 1.0e-9
    if E < V0:
        kap = math.sqrt(TWO_M_OVER_HBAR2 * (V0 - E))
        return 1.0 / (1.0 + V0 ** 2 * math.sinh(kap * a) ** 2
                      / (4.0 * E * (V0 - E)))
    q = math.sqrt(TWO_M_OVER_HBAR2 * (E - V0))
    return 1.0 / (1.0 + V0 ** 2 * math.sin(q * a) ** 2
                  / (4.0 * E * (E - V0)))


_NICE = (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)


def nice_limit(value):
    if value <= 0 or not np.isfinite(value):
        return 1.0
    exponent = math.floor(math.log10(value))
    frac = value / 10.0 ** exponent
    for m in _NICE:
        if frac <= m + 1e-12:
            return m * 10.0 ** exponent
    return 10.0 ** (exponent + 1)


def _format_div(value):
    return f"{value:.4g}" if value >= 0.01 else f"{value:.1e}"


def main() -> None:
    plt.rcParams.update({
        "font.size": FONT_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 1,
        "ytick.labelsize": FONT_SIZE - 1,
        "legend.fontsize": FONT_SIZE - 1,
    })

    fig = plt.figure(figsize=WINDOW_INCHES)
    fig.canvas.manager.set_window_title(
        "Quantum Tunnelling through a Rectangular Barrier")

    # --- panel geometry, derived from MEASURE_PANEL_SHARE ---------------
    LEFT, WIDTH = 0.085, 0.845
    TOP_EDGE = 0.895          # top of the upper panel (room for the legend)
    PANELS_BOTTOM = 0.190     # everything below this is sliders and text
    PANEL_GAP = 0.095         # room for the measurement panel's heading

    usable = TOP_EDGE - PANELS_BOTTOM - PANEL_GAP
    share = min(max(MEASURE_PANEL_SHARE, 0.20), 0.80)
    bot_h = usable * share
    top_h = usable * (1.0 - share)

    ax_top = fig.add_axes((LEFT, PANELS_BOTTOM + bot_h + PANEL_GAP,
                           WIDTH, top_h))
    ax_en = ax_top.twinx()
    ax_bot = fig.add_axes((LEFT, PANELS_BOTTOM, WIDTH, bot_h))

    # --- all three sliders on one row -----------------------------------
    SLIDER_Y, SLIDER_H = 0.068, 0.030
    slot = WIDTH / 3.0                 # width of one slider's share
    def _slider_axes(i):
        return fig.add_axes((LEFT + i * slot + 0.032, SLIDER_Y,
                             slot - 0.098, SLIDER_H))

    ax_sE, ax_sV, ax_sa = (_slider_axes(0), _slider_axes(1), _slider_axes(2))

    s_E = Slider(ax_sE, "$E$", E_MIN, E_MAX, valinit=0.300,
                 valstep=E_STEP, valfmt="%.3f", color="tab:green")
    s_V = Slider(ax_sV, "$V_0$", V_MIN, V_MAX, valinit=0.500,
                 valstep=V_STEP, valfmt="%.3f", color="magenta")
    s_a = Slider(ax_sa, "$a$", A_MIN, A_MAX, valinit=0.500,
                 valstep=A_STEP, valfmt="%.3f", color="tab:grey")

    info = fig.text(0.5, 0.014, "", fontsize=READOUT_SIZE, ha="center",
                    family="monospace")
    key = fig.text(0.5, 0.111, "", fontsize=READOUT_SIZE, ha="center",
                   color="#b00000", family="monospace")

    x = np.linspace(X_MIN, X_MAX, N_POINTS)

    def update(_event=None) -> None:
        E, V0, a = float(s_E.val), float(s_V.val), float(s_a.val)
        r, C, D, t, k, kappa = solve_coefficients(E, V0, a)
        psi = wavefunction(x, r, C, D, t, k, kappa, a)
        t_abs = float(abs(t))
        T, R = t_abs ** 2, float(abs(r)) ** 2

        # ---------------- top panel ----------------
        ax_top.clear()
        ax_en.clear()
        # Axes.clear() sends a twinned axis back to the left-hand default,
        # so the energy axis must be re-assigned to the right every redraw.
        # Without this its label and ticks drift onto the left and collide
        # with the amplitude axis.
        ax_en.yaxis.set_ticks_position("right")
        ax_en.yaxis.set_label_position("right")

        # The measurement panel magnifies x > x0, so mark that stretch here.
        x0 = min(a + BUFFER, X_MAX - 0.5)

        if COLOUR_TRANSMITTED:
            left = x <= a
            right = x >= a
            ax_top.plot(x[left], np.real(psi[left]), color="tab:blue",
                        lw=CURVE_WIDTH_MAIN, label=r"Re $\psi(x)$")
            ax_top.plot(x[right], np.real(psi[right]),
                        color=TRANSMITTED_COLOUR, lw=CURVE_WIDTH_MAIN,
                        label="transmitted")
        else:
            ax_top.plot(x, np.real(psi), color="tab:blue",
                        lw=CURVE_WIDTH_MAIN, label=r"Re $\psi(x)$")

        ax_top.plot(x, np.abs(psi), color="0.45", lw=0.9, ls="--",
                    label=r"$|\psi(x)|$")
        ax_top.axvspan(0.0, a, color="0.5", alpha=0.18, lw=0)
        if TINT_MEASURED_REGION:
            ax_top.axvspan(x0, X_MAX, color=TRANSMITTED_COLOUR,
                           alpha=0.07, lw=0)
        ax_top.axhline(0.0, color="0.3", lw=0.8)

        y_top = nice_limit(1.05 * float(np.max(np.abs(psi))))
        ax_top.set_xlim(X_MIN, X_MAX)
        ax_top.set_ylim(-y_top, y_top)
        ax_top.yaxis.set_major_locator(
            tck.MultipleLocator(y_top / MAJOR_DIVISIONS))
        ax_top.yaxis.set_minor_locator(tck.AutoMinorLocator(MINOR_DIVISIONS))
        ax_top.xaxis.set_major_locator(tck.MultipleLocator(0.5))
        ax_top.xaxis.set_minor_locator(tck.AutoMinorLocator(MINOR_DIVISIONS))
        _apply_grid(ax_top)
        #ax_top.set_xlabel("x")

        # The amplitude scale is shown so that students can see the
        # transmitted wave here has exactly the height they measure below.
        if SHOW_AMPLITUDE_AXIS:
            ax_top.set_ylabel(AMPLITUDE_LABEL)
        else:
            ax_top.tick_params(axis="y", which="both",
                               left=False, labelleft=False)

        if MARK_T_LEVEL:
            ax_top.hlines([t_abs, -t_abs], x0, X_MAX,
                          color=TRANSMITTED_COLOUR, ls=":", lw=1.4)
            ax_top.annotate(
                r"$|t|$", xy=(X_MAX, t_abs), xytext=(-6, 4),
                textcoords="offset points", ha="right", va="bottom",
                color=TRANSMITTED_COLOUR, fontsize=FONT_SIZE)
            ax_top.annotate(
                "magnified below", xy=(0.5 * (x0 + X_MAX), -y_top),
                xytext=(0, 6), textcoords="offset points",
                ha="center", va="bottom", color=TRANSMITTED_COLOUR,
                fontsize=FONT_SIZE - 2)

        ax_top.set_title("Quantum tunnelling through a rectangular barrier",
                         pad=30 if LEGEND_ABOVE else 8)

        V = np.where((x >= 0.0) & (x <= a), V0, 0.0)
        ax_en.plot(x, V, color="magenta", lw=1.6, label=r"$V(x)$")
        ax_en.axhline(E, color="green", ls="--", lw=1.4, label=r"$E$")
        v_top = nice_limit(1.35 * max(V0, E))
        ax_en.set_ylim(-0.08 * v_top, v_top)
        ax_en.set_ylabel(ENERGY_LABEL, labelpad=8)

        h1, l1 = ax_top.get_legend_handles_labels()
        h2, l2 = ax_en.get_legend_handles_labels()
        if LEGEND_ABOVE:
            ax_top.legend(h1 + h2, l1 + l2, loc="lower center",
                          bbox_to_anchor=(0.5, 1.005),
                          ncol=len(h1 + h2), frameon=False,
                          borderaxespad=0.0, columnspacing=2.4)
        else:
            ax_top.legend(h1 + h2, l1 + l2, loc="upper right", ncol=4,
                          framealpha=0.9)

        # ---------------- measurement window ----------------
        ax_bot.clear()
        xm = np.linspace(x0, X_MAX, 2000)
        psi_m = t * np.exp(1j * k * xm)

        y_bot = nice_limit(1.20 * t_abs)
        major = y_bot / MAJOR_DIVISIONS
        minor = major / MINOR_DIVISIONS

        ax_bot.plot(xm, np.real(psi_m), color="tab:red",
                    lw=CURVE_WIDTH_MEASURE)
        ax_bot.axhline(0.0, color="0.3", lw=0.8)
        ax_bot.set_xlim(x0, X_MAX)
        ax_bot.set_ylim(-y_bot, y_bot)
        ax_bot.yaxis.set_major_locator(tck.MultipleLocator(major))
        ax_bot.yaxis.set_minor_locator(tck.AutoMinorLocator(MINOR_DIVISIONS))
        ax_bot.xaxis.set_major_locator(tck.MultipleLocator(0.25))
        ax_bot.xaxis.set_minor_locator(tck.AutoMinorLocator(MINOR_DIVISIONS))
        _apply_grid(ax_bot)
        ax_bot.set_xlabel("x   (region III, beyond the barrier)")
        ax_bot.set_ylabel("Transmitted amplitude\n(same scale, magnified)")
        ax_bot.set_title(
            "MEASUREMENT WINDOW  -  read the peak height of the red curve "
            f" =  |t|      (1 small division = {_format_div(minor)})")

        info.set_text(INSTRUCTION)

        if INSTRUCTOR:
            key.set_text(
                f"INSTRUCTOR KEY   |t| = {t_abs:.5f}   T = {T:.5f}   "
                f"R = {R:.5f}   R+T = {R + T:.6f}   "
                f"T(analytic) = {transmission_analytical(E, V0, a):.5f}")

        fig.canvas.draw_idle()

    for s in (s_E, s_V, s_a):
        s.on_changed(update)

    update()

    if START_MAXIMISED:
        try:                       # works on TkAgg
            fig.canvas.manager.window.state("zoomed")
        except Exception:
            try:                   # works on Qt backends
                fig.canvas.manager.window.showMaximized()
            except Exception:
                pass

    plt.show()


def _startup_check():
    print("  Quantum Tunnelling Experiment")
    print(f"  python      : {sys.version.split()[0]}")
    print(f"  numpy       : {np.__version__}")
    print(f"  matplotlib  : {matplotlib.__version__}")
    print(f"  backend     : {matplotlib.get_backend()}")
    if not _BACKEND_OK or matplotlib.get_backend().lower() in ("agg", "pdf",
                                                              "svg", "ps"):
        print()
        print("  *** No interactive plotting backend is available.        ***")
        print("  *** The window cannot open.  Install tk support with:    ***")
        print("  ***     conda install -c conda-forge tk matplotlib -y    ***")
        return False
    print("  Opening the experiment window...")
    print()
    return True


if __name__ == "__main__":
    try:
        if not _startup_check():
            input("  Press Enter to close. ")
            sys.exit(1)
        main()
    except Exception:
        print()
        print("  The experiment could not start.  Details:")
        print()
        traceback.print_exc()
        print()
        input("  Press Enter to close. ")
        sys.exit(1)
