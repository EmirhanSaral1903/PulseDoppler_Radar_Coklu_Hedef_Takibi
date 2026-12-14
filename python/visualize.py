"""C++ zincirinin ciktilarindan (outputs/) rapor grafiklerini uretir.

Kullanim:
    python python/visualize.py [--run outputs/run] [--mc outputs/mc] [--bench outputs/benchmark.csv]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Sabit sirali kategorik palet (renk koru dostu, dogrulanmis referans palet)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
TRACKERS = ["EKF+GNN", "EKF+JPDA", "IMM+GNN", "IMM+JPDA"]
TRACKER_COLOR = {n: CAT[i] for i, n in enumerate(TRACKERS)}

C = 299792458.0

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#b3b3b3", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2.0,
})


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in rows[0].keys():
        col = [r[k] for r in rows]
        try:
            out[k] = np.array([float(v) for v in col])
        except ValueError:
            out[k] = np.array(col)
    return out


def meta(path: Path) -> dict[str, str]:
    return {r["key"]: r["value"] for r in csv.DictReader(open(path, encoding="utf-8"))}


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


# ----------------------------------------------------------------------------------------
def fig_waveform(out: Path):
    """LFM darbe, anlik frekans ve uyumlu filtre cikisi (rect vs Taylor)."""
    B, Tp, fs = 8e6, 20e-6, 10e6
    n = int(round(Tp * fs))
    t = np.arange(n) / fs - Tp / 2
    s = np.exp(1j * np.pi * (B / Tp) * t**2)
    # yuksek cozunurluklu sikistirma: 8x asiri ornekleme ile
    N, U = 2048, 8

    def taylor(n, nbar=4, sll=35):
        eta = 10 ** (sll / 20)
        A = np.arccosh(eta) / np.pi
        s2 = nbar**2 / (A**2 + (nbar - 0.5) ** 2)
        F = np.zeros(nbar)
        for m in range(1, nbar):
            num = np.prod([1 - (m * m / s2) / (A**2 + (i - 0.5) ** 2) for i in range(1, nbar)])
            den = np.prod([1 - m * m / i**2 for i in range(1, nbar) if i != m])
            F[m] = (-1) ** (m + 1) * num / (2 * den)
        x = (np.arange(n) - n / 2 + 0.5) / n
        w = 1 + 2 * sum(F[m] * np.cos(2 * np.pi * m * x) for m in range(1, nbar))
        return w / w.max()

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    ax[0].plot(t * 1e6, s.real, color=CAT[0], lw=1.0)
    ax[0].set(title="LFM darbe (gercel kisim)", xlabel="t [us]", ylabel="genlik")
    ax[1].plot(t * 1e6, (B / Tp) * t / 1e6, color=CAT[0])
    ax[1].set(title="Anlik frekans", xlabel="t [us]", ylabel="f [MHz]")
    for i, (name, w) in enumerate([("Pencere yok", np.ones(n)), ("Taylor (nbar=4, -35 dB)", taylor(n))]):
        h = w * s
        h = h / np.linalg.norm(h)
        X = np.fft.fft(s, N) * np.conj(np.fft.fft(h, N))
        Y = np.zeros(N * U, complex)
        Y[: N // 2] = X[: N // 2]
        Y[-N // 2:] = X[N // 2:]
        y = np.fft.ifft(Y) * U
        p = db(np.abs(y) ** 2)
        p -= p.max()
        lag = (np.arange(N * U) / U) * (C / (2 * fs))
        lag[lag > lag[-1] / 2] -= lag[-1] + C / (2 * fs) / U
        o = np.argsort(lag)
        ax[2].plot(lag[o], p[o], color=CAT[i], lw=1.4, label=name)
    ax[2].set(title="Darbe sikistirma cikisi", xlabel="menzil farki [m]", ylabel="dB", xlim=(-150, 150), ylim=(-60, 3))
    ax[2].axhline(-13.26, color=TEXT2, lw=0.8, ls="--")
    ax[2].text(148, -12.4, "-13.26 dB (sinc PSLR)", ha="right", color=TEXT2, fontsize=8)
    ax[2].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "waveform_pulse_compression.png")
    plt.close(fig)


def fig_mti_response(out: Path):
    """2/3 darbeli iptal ediciler ve DC izdusumunun hiz cevabi (PRF=10 kHz, N=64, Hamming)."""
    lam, prf, P, Nd = 0.1, 10e3, 64, 64
    v = np.linspace(-250, 250, 2001)

    def response(mode):
        res = []
        for vi in v:
            fd = -2 * vi / lam
            x = np.exp(1j * 2 * np.pi * fd * np.arange(P) / prf)
            if mode == "2pulse":
                y = (x[1:] - x[:-1]) / np.sqrt(2)
            elif mode == "3pulse":
                y = (x[2:] - 2 * x[1:-1] + x[:-2]) / np.sqrt(6)
            elif mode == "dc":
                y = (x - x.mean()) * np.sqrt(P / (P - 1))
            else:
                y = x
            w = np.hamming(len(y))
            w /= np.linalg.norm(w)
            res.append(np.max(np.abs(np.fft.fft(y * w, Nd)) ** 2))
        return db(np.array(res))

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names = [("none", "MTI yok"), ("dc", "DC izdusumu (varsayilan)"), ("2pulse", "2 darbeli"), ("3pulse", "3 darbeli")]
    for i, (m, label) in enumerate(names):
        ax.plot(v, response(m), color=CAT[i], lw=1.6, label=label)
    ax.set(xlabel="radyal hiz [m/s]", ylabel="SNR kazanci [dB]", ylim=(-40, 22),
           title="MTI + Doppler filtre bankasi hiz cevabi (PRF 10 kHz, 64 darbe)")
    ax.axvspan(-11.7, 11.7, color="#efefef", zorder=0)
    ax.text(0, -37, "CFAR centigi\n(+-1 hucre)", ha="center", color=TEXT2, fontsize=8)
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "mti_velocity_response.png")
    plt.close(fig)


def fig_rd_maps(run: Path, out: Path, beam: int | None = None):
    snap = run / "snapshot"
    if not snap.exists():
        return
    m = meta(snap / "meta.csv")
    if beam is None:  # anlik goruntude en cok guclu tespit iceren huzme
        det0 = read_csv(run / "detections.csv")
        s0 = (det0["frame"] == int(float(m["frame"]))) & (det0["snr_db"] > 20)
        beam = int(np.bincount(det0["beam"][s0].astype(int)).argmax()) if s0.any() else 4
    rb, prf, lam, nd = float(m["range_bin"]), float(m["prf"]), float(m["lambda"]), int(m["num_doppler"])
    raw = np.load(snap / f"rd_nomti_beam{beam}.npy")
    mti = np.load(snap / f"rd_mti_beam{beam}.npy")
    thr = np.load(snap / f"cfar_thr_beam{beam}.npy")
    nr = raw.shape[1]
    rng_km = np.arange(nr) * rb / 1e3
    vel = -((np.arange(nd) - nd / 2) * prf / nd) * lam / 2
    ext = [rng_km[0], rng_km[-1], vel[-1], vel[0]]
    det = read_csv(run / "detections.csv")
    frame = int(float(m["frame"]))
    sel = (det["frame"] == frame) & (det["beam"] == beam)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained",
                           gridspec_kw={"width_ratios": [1, 1.12, 1.05]})
    for a, data, title in [(ax[0], raw, "MTI oncesi"), (ax[1], mti, "MTI sonrasi + CFAR tespitleri")]:
        im = a.imshow(db(data), aspect="auto", extent=ext, cmap=SEQ, vmin=0, vmax=60, interpolation="nearest")
        a.set(title=f"Huzme {beam}: {title}", xlabel="menzil [km]", ylabel="radyal hiz [m/s]")
        a.grid(False)
    ax[1].scatter(det["range"][sel] / 1e3, det["range_rate"][sel], s=46, facecolors="none", edgecolors=CAT[1], lw=1.5,
                  label="tespit (tepe)")
    ax[1].legend(loc="lower right", fontsize=8)
    cb = fig.colorbar(im, ax=ax[1], pad=0.02, fraction=0.05)
    cb.set_label("SNR [dB]")
    # Tespit iceren Doppler satirinda menzil kesiti + esik
    if sel.any():
        k = int(det["dbin"][sel][np.argmax(det["snr_db"][sel])])
    else:
        k = nd // 2 + 5
    ax[2].plot(rng_km, db(mti[k]), color=CAT[0], lw=1.0, label="MTI sonrasi guc")
    t = thr[k].copy()
    t[~np.isfinite(t)] = np.nan
    ax[2].plot(rng_km, db(t), color=CAT[1], lw=1.6, label="CA-CFAR esigi (Pfa=1e-6)")
    ax[2].set(title=f"Doppler satiri {k} ({vel[k]:+.1f} m/s) menzil kesiti", xlabel="menzil [km]", ylabel="dB")
    ax[2].legend(loc="upper right", fontsize=8)
    fig.savefig(out / "range_doppler_cfar.png")
    plt.close(fig)

    # Sikistirma oncesi/sonrasi tek darbe
    rawc = np.load(snap / "raw_beam4.npy")
    pc = np.load(snap / "pc_beam4.npy")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(np.arange(rawc.shape[1]) * rb / 1e3, db(np.abs(rawc[0]) ** 2), color="#b3b3b3", lw=0.8,
            label="ham eko (darbe 0)")
    ax.plot(np.arange(pc.shape[1]) * rb / 1e3, db(np.abs(pc[0]) ** 2), color=CAT[0], lw=1.0, label="darbe sikistirma sonrasi")
    ax.set(xlabel="menzil [km]", ylabel="guc [dB, gurultu=0]", title="Tek darbe: kargasa + hedefler, sikistirma kazanci")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "pulse_compression_profile.png")
    plt.close(fig)


def _tracks(run: Path, name: str):
    return read_csv(run / f"tracks_{name}.csv")


def fig_ppi(run: Path, out: Path):
    truth = read_csv(run / "truth.csv")
    det = read_csv(run / "detections.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True, sharey=True)
    for ax, name in zip(axes, ["EKF+GNN", "IMM+JPDA"]):
        tr = _tracks(run, name)
        # Sektor sinirlari
        for az in (-30, 30):
            a = np.radians(az)
            ax.plot([0, 12.5 * np.sin(a)], [0, 12.5 * np.cos(a)], color="#cccccc", lw=0.8)
        th = np.radians(np.linspace(-30, 30, 100))
        for r in (4, 8, 12):
            ax.plot(r * np.sin(th), r * np.cos(th), color="#e0e0e0", lw=0.6)
        x = det["range"] * np.sin(det["azimuth"]) / 1e3
        y = det["range"] * np.cos(det["azimuth"]) / 1e3
        ax.scatter(x, y, s=3, color="#c8c8c8", label="tespitler (tum taramalar)", zorder=1)
        for tid in np.unique(truth["id"]):
            m = truth["id"] == tid
            ax.plot(truth["x"][m] / 1e3, truth["y"][m] / 1e3, color="#7a7a7a", lw=1.0, ls="--", zorder=2)
            ax.text(truth["x"][m][0] / 1e3, truth["y"][m][0] / 1e3 + 0.15, f"T{int(tid)}", color=TEXT2, fontsize=8)
        conf = tr["status"] == 1
        ids, counts = np.unique(tr["id"][conf], return_counts=True)
        ids = ids[np.argsort(-counts)]
        long_ids = [i for i in ids if (tr["id"][conf] == i).sum() >= 4]
        for j, tid in enumerate(long_ids):
            m = conf & (tr["id"] == tid)
            col = CAT[j] if j < len(CAT) else "#555555"
            ax.plot(tr["x"][m] / 1e3, tr["y"][m] / 1e3, color=col, lw=2.0, zorder=3)
        n_tracks = len(long_ids)
        ax.set(title=f"{name}: {n_tracks} dogrulanmis iz (>=4 tarama)", xlabel="dogu [km]", ylabel="kuzey [km]")
        ax.set_aspect("equal")
        ax.plot([], [], color="#7a7a7a", ls="--", lw=1, label="gercek yorunge")
        ax.plot([], [], color=CAT[0], lw=2, label="iz (renk = iz kimligi)")
        ax.legend(loc="lower left", fontsize=8)
    axes[0].set_xlim(-7.5, 7.5)
    axes[0].set_ylim(0, 12.5)
    fig.tight_layout()
    fig.savefig(out / "ppi_tracks.png")
    plt.close(fig)


def fig_ospa(run: Path, out: Path):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for name in TRACKERS:
        p = run / f"ospa_{name}.csv"
        if not p.exists():
            continue
        d = read_csv(p)
        ax.plot(d["frame"], d["ospa"], color=TRACKER_COLOR[name], lw=1.6, label=name)
    ax.axvspan(20, 35, color="#f3f3f3", zorder=0)
    ax.axvspan(40, 55, color="#f3f3f3", zorder=0)
    ax.text(27.5, 205, "T1 donus", ha="center", color=TEXT2, fontsize=8)
    ax.text(47.5, 205, "T1 donus", ha="center", color=TEXT2, fontsize=8)
    ax.set(xlabel="tarama (t [s])", ylabel="OSPA [m] (c=200, p=2)", ylim=(0, 215), title="Coklu hedef takip hatasi (OSPA)")
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(out / "ospa.png")
    plt.close(fig)


def fig_imm(run: Path, out: Path):
    truth = read_csv(run / "truth.csv")
    tr = _tracks(run, "IMM+JPDA")
    m1 = truth["id"] == 1
    # T1'e en cok eslesen iz
    best, best_n = None, 0
    for tid in np.unique(tr["id"]):
        m = (tr["id"] == tid) & (tr["status"] == 1)
        n = 0
        for f, x, y in zip(tr["frame"][m], tr["x"][m], tr["y"][m]):
            g = m1 & (truth["frame"] == f)
            if g.any() and np.hypot(truth["x"][g][0] - x, truth["y"][g][0] - y) < 150:
                n += 1
        if n > best_n:
            best, best_n = tid, n
    if best is None:
        return
    m = tr["id"] == best
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    for c, lab, col in [("mu_cv", "CV", CAT[0]), ("mu_ctp", "CT +5 deg/s (sol)", CAT[1]), ("mu_ctm", "CT -5 deg/s (sag)", CAT[2])]:
        ax[0].plot(tr["frame"][m], tr[c][m], color=col, label=lab)
    for a in ax:
        a.axvspan(20, 35, color="#f3f3f3", zorder=0)
        a.axvspan(40, 55, color="#f3f3f3", zorder=0)
    ax[0].set(ylabel="model olasiligi", ylim=(-0.02, 1.02), title=f"IMM model olasiliklari (T1, iz {int(best)}); gercek: -6 deg/s ve +6 deg/s donusler")
    ax[0].legend(loc="center left", fontsize=8)
    # Konum hatasi IMM vs EKF
    for name in ["EKF+GNN", "IMM+JPDA"]:
        t2 = _tracks(run, name)
        errs, fr = [], []
        for f in np.unique(truth["frame"][m1]):
            g = m1 & (truth["frame"] == f)
            c = (t2["frame"] == f) & (t2["status"] == 1)
            if not c.any():
                continue
            d = np.hypot(t2["x"][c] - truth["x"][g][0], t2["y"][c] - truth["y"][g][0])
            if d.min() < 150:
                errs.append(d.min())
                fr.append(f)
        fr, errs = np.array(fr, float), np.array(errs, float)
        brk = np.where(np.diff(fr) > 1)[0] + 1  # iz kaybinda cizgiyi kes
        fr, errs = np.insert(fr, brk, np.nan), np.insert(errs, brk, np.nan)
        ax[1].plot(fr, errs, "o-", ms=3, lw=1.2, color=TRACKER_COLOR[name], label=name)
    ax[1].set(xlabel="tarama (t [s])", ylabel="T1 konum hatasi [m]", title="Bosluklar: iz kaybi")
    ax[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "imm_model_probabilities.png")
    plt.close(fig)


def fig_tracking_summary(mc: Path, out: Path):
    p = mc / "tracking_summary.csv"
    if not p.exists():
        return
    d = read_csv(p)
    names = list(d["tracker"])
    metrics = [("ospa", "Ortalama OSPA [m]"), ("pos_rmse", "Konum RMSE [m]"), ("vel_rmse", "Hiz RMSE [m/s]"),
               ("id_switches", "Iz kimligi degisimi"), ("coverage", "Kapsama orani"), ("false_tracks_per_scan", "Yanlis iz / tarama")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 3.0))
    for ax, (k, title) in zip(axes, metrics):
        vals = d[k]
        y = np.arange(len(names))
        ax.barh(y, vals, color=[TRACKER_COLOR.get(n, CAT[0]) for n in names], height=0.6, edgecolor="white", linewidth=2)
        ax.set_yticks(y, names if ax is axes[0] else [""] * len(names))
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.2f}" if v < 10 else f" {v:.1f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, max(vals) * 1.35 if max(vals) > 0 else 1)
    fig.suptitle(f"Takip basarimi, {int(d['mc_runs'][0])} Monte Carlo kosusu ortalamasi", y=1.03)
    fig.tight_layout()
    fig.savefig(out / "tracking_summary_mc.png", bbox_inches="tight")
    plt.close(fig)


def fig_benchmark(bench: Path, out: Path):
    if not bench.exists():
        return
    rows = list(csv.DictReader(open(bench, encoding="utf-8")))
    stages = [r for r in rows if r["threads"] == "1" and r["gflops"] != "" and not r["stage"].startswith("TAM")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    names = [r["stage"] for r in stages]
    vals = [float(r["mean_us"]) / 1e3 for r in stages]
    y = np.arange(len(names))
    ax[0].barh(y, vals, color=CAT[0], height=0.6)
    ax[0].set_yticks(y, names)
    ax[0].invert_yaxis()
    ax[0].grid(axis="y", visible=False)
    for yi, v in zip(y, vals):
        ax[0].text(v, yi, f" {v:.2f} ms", va="center", fontsize=8)
    ax[0].set(xlabel="sure [ms] (tek huzme, tek kanal, 1 is parcacigi)", title="Asama sureleri",
              xlim=(0, max(vals) * 1.3))
    # Takip olceklenebilirligi
    for i, name in enumerate(TRACKERS):
        pts = [(int(r["stage"].split("_N")[1]), float(r["mean_us"])) for r in rows
               if r["stage"].startswith(f"track_{name}_N")]
        if pts:
            pts.sort()
            ax[1].plot([p[0] for p in pts], [p[1] / 1e3 for p in pts], "o-", ms=5, color=TRACKER_COLOR[name], label=name)
    ax[1].set(xlabel="hedef sayisi", ylabel="takip adimi [ms]", title="Takip adimi suresi", yscale="log", xscale="log")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "benchmark.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="outputs/run")
    ap.add_argument("--mc", default="outputs/mc")
    ap.add_argument("--bench", default="outputs/benchmark.csv")
    ap.add_argument("--out", default="outputs/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    run = Path(a.run)
    fig_waveform(out)
    fig_mti_response(out)
    if run.exists():
        fig_rd_maps(run, out)
        fig_ppi(run, out)
        fig_ospa(run, out)
        fig_imm(run, out)
    fig_tracking_summary(Path(a.mc), out)
    fig_benchmark(Path(a.bench), out)
    print("Grafikler:", out.resolve())


if __name__ == "__main__":
    main()
