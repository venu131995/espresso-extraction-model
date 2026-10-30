"""Animation of one fine-grind shot (GS 1.1) through a two-path bed with
dissolution-permeability feedback: liquid concentration, local extraction and the
radial solute profile inside a boulder, for the more and the less porous path."""

from __future__ import annotations

import time

import numpy as np

from common import C, DT, NR, NZ, FIGURES, load_json, save_json, style

from espresso_model import cases, simulate
from espresso_model.studies import pressure_shot, two_path

HET = load_json("heterogeneity.json")
CAL = load_json("calibration.json")["calibration"]["free"]
GS, DELTA = 1.1, 0.02


def main():
    t0 = time.time()
    key = f"theta_true,delta={DELTA}"
    k_ref = HET["B_feedback_pressure"][key]["k_ref"][0]
    b = cases.consistent_case(GS, CAL["Ds"], ey_max=CAL["EY_max"], Nz=NZ, Nr=NR, dt=DT)
    c = two_path(pressure_shot(b, cases.P_EXP, k_ref), DELTA, HET["theta_true"])
    c.store_fields_every = 0.25
    r = simulate(c)
    snaps = r["snapshots"]
    paths = r["paths"]
    z = (np.arange(c.Nz) + 0.5) / c.Nz * c.L * 1e3
    rr = paths[0].spheres[1].r / paths[0].spheres[1].a
    cs0 = c.classes[1].cs0
    dry = [c.rho_dry_bed * p.s for p in paths]
    t_hist, ey_hist = r["t"], r["EY"] * 100

    plt = style()
    import matplotlib
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    cols = [C["orange"], C["blue"]]
    names = ["more porous path", "less porous path"]
    l_c = [ax[0, 0].plot([], [], color=cols[i], lw=2, label=names[i])[0] for i in range(2)]
    l_e = [ax[0, 1].plot([], [], color=cols[i], lw=2, label=names[i])[0] for i in range(2)]
    l_r = [ax[1, 0].plot([], [], color=cols[i], lw=2, label=names[i])[0] for i in range(2)]
    l_t, = ax[1, 1].plot([], [], color=C["black"], lw=2, label="cup")
    ax[0, 0].set(xlim=(0, c.L * 1e3), ylim=(0, 1.05 * max(s["paths"][i]["c"].max() for s in snaps for i in range(2))),
                 xlabel="depth from inlet (mm)", ylabel="dissolved solids in pore liquid (kg/m³)", title="(a) liquid between grains")
    ax[0, 1].set(xlim=(0, c.L * 1e3), ylim=(0, CAL["EY_max"] * 100), xlabel="depth from inlet (mm)",
                 ylabel="local extraction yield (%)", title="(b) how much each layer has given up")
    ax[1, 0].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="r / a  (boulder centre → surface)", ylabel="c_s / c_s0",
                 title="(c) inside a boulder at mid-depth")
    ax[1, 1].set(xlim=(0, r["t_shot"]), ylim=(0, 1.1 * ey_hist[-1]), xlabel="time (s)", ylabel="extraction yield in cup (%)",
                 title="(d) cup")
    for a in ax.ravel():
        a.legend(fontsize=8, loc="best")
    title = fig.suptitle("")
    jm = c.Nz // 2

    def frame(k):
        s = snaps[k]
        for i in range(2):
            ps = s["paths"][i]
            l_c[i].set_data(z, ps["c"])
            m = sum(paths[i].nden[j] * (ps["cg"][j] @ paths[i].Vn[j]) for j in range(2))
            l_e[i].set_data(z, (paths[i].m0 - m) / dry[i] * 100)
            l_r[i].set_data(rr, ps["cg"][1][jm] / cs0)
        sel = t_hist <= s["t"] + 1e-9
        l_t.set_data(t_hist[sel], ey_hist[sel])
        title.set_text(f"Fine grind (GS {GS}), two-path bed with dissolution feedback, 6 bar — t = {s['t']:.1f} s")
        return l_c + l_e + l_r + [l_t, title]

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    anim = FuncAnimation(fig, frame, frames=len(snaps), blit=False)
    anim.save(FIGURES / "shot_two_path.mp4", writer=FFMpegWriter(fps=12, bitrate=1800))
    anim.save(FIGURES / "shot_two_path.gif", writer=PillowWriter(fps=8), dpi=70)
    frame(len(snaps) - 1)
    fig.savefig(FIGURES / "fig7_shot_final_frame.png")
    save_json("animation.json", {"GS": GS, "delta": DELTA, "k_ref": k_ref, "n_frames": len(snaps), "t_shot": r["t_shot"],
                                 "EY": r["EY_final"] * 100, "EY_per_path": r["EY_per_path"] * 100,
                                 "mass_balance_rel_err": r["mass_balance_rel_err"], "runtime_s": time.time() - t0})
    print(f"animation done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
