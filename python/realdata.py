"""Gercek radar verisini C++ zincirine (apps/radar_realdata) baglayan araclar.

Alt komutlar
------------
ti2npy     TI mmWave + DCA1000EVM ham ADC kaydini (.bin) complex64 .npy kubune cevirir
           (sekil: rx, chirp, ornek). xWR16xx/18xx/68xx (IWR6843 dahil) kompleks 2x
           LVDS formati: int16 dizisinde her 4 deger [I0, I1, Q0, Q1] -> iki ornek
           (TI SWRA581 "Mmwave Radar Device ADC Raw Data Capture", readDCA1000.m).
synth-ti   Bilinen hedeflerle sentetik bir DCA1000 .bin dosyasi uretir. Format
           donusturucusunu ve FMCW isleme zincirini gercek kart olmadan uctan uca
           dogrulamak icin kullanilir (gidis-donus testi).
carrada-rd CARRADA veri setindeki bir RD matrisini (.npy) C++ CFAR'a uygun float32
           2B diziye donusturur (Doppler x menzil).

Ornek
-----
    python python/realdata.py synth-ti outputs/realdata/synth.bin
    python python/realdata.py ti2npy outputs/realdata/synth.bin outputs/realdata/cube.npy
    build/radar_realdata --adc outputs/realdata/cube.npy outputs/realdata 60.25e9 60e12 10e6 100e-6
    python python/realdata.py check outputs/realdata
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

C = 299792458.0

# Sentetik dogrulama senaryosu (synth-ti ve check ayni tanimi kullanir)
SYNTH = {
    "fc": 60.25e9, "slope": 60e12, "fs": 10e6, "chirp_period": 100e-6,
    "num_rx": 4, "num_chirps": 64, "num_samples": 256, "num_frames": 2,
    # (menzil [m], radyal hiz [m/s] (+ uzaklasan), SNR/ornek [dB])
    "targets": [(3.2, 1.5, 5.0), (7.75, -2.4, 0.0), (11.0, 0.0, 8.0)],
}


def read_dca1000(path: Path, num_samples: int, num_rx: int, num_chirps: int, frame: int = 0,
                 num_tx: int = 1, tx: int = 0) -> np.ndarray:
    """DCA1000 kompleks kaydindan tek bir cerceveyi okur -> (rx, chirp, ornek) complex64.

    TDM-MIMO kayitlarinda chirp'ler TX sirasina gore serpistirilmistir; num_chirps toplam
    (tum TX'ler) chirp sayisidir ve yalnizca `tx` indeksli olanlar dondurulur.
    """
    raw = np.fromfile(path, dtype=np.int16)
    per_frame = num_samples * num_rx * num_chirps * 2  # I + Q
    if raw.size < per_frame * (frame + 1):
        raise ValueError(f"Dosyada {raw.size // per_frame} cerceve var, {frame} istendi")
    d = raw[frame * per_frame:(frame + 1) * per_frame].astype(np.float32)
    d = d.reshape(-1, 4)  # [I0, I1, Q0, Q1]
    lvds = np.empty(d.shape[0] * 2, dtype=np.complex64)
    lvds[0::2] = d[:, 0] + 1j * d[:, 2]
    lvds[1::2] = d[:, 1] + 1j * d[:, 3]
    cube = lvds.reshape(num_chirps, num_rx, num_samples)  # chirp basina RX0..RXn bloklari
    cube = cube[tx::num_tx]
    return np.ascontiguousarray(cube.transpose(1, 0, 2))


def write_dca1000(path: Path, frames: list[np.ndarray]) -> None:
    """(rx, chirp, ornek) kompleks kupleri DCA1000 kompleks 2x LVDS formatinda yazar."""
    out = []
    for cube in frames:
        lv = cube.transpose(1, 0, 2).reshape(-1)  # chirp, rx, ornek
        q = np.empty((lv.size // 2, 4), dtype=np.int16)
        q[:, 0] = np.round(lv[0::2].real)
        q[:, 1] = np.round(lv[1::2].real)
        q[:, 2] = np.round(lv[0::2].imag)
        q[:, 3] = np.round(lv[1::2].imag)
        out.append(q.reshape(-1))
    np.concatenate(out).tofile(path)


def synth_ti(path: Path, seed: int = 0) -> None:
    s = SYNTH
    rng = np.random.default_rng(seed)
    lam = C / s["fc"]
    t = np.arange(s["num_samples"]) / s["fs"]
    frames = []
    for _ in range(s["num_frames"]):
        noise_amp = 40.0  # ADC birimleri
        cube = (rng.normal(size=(s["num_rx"], s["num_chirps"], s["num_samples"]))
                + 1j * rng.normal(size=(s["num_rx"], s["num_chirps"], s["num_samples"]))) * noise_amp / np.sqrt(2)
        cube += 300.0  # statik DC sizintisi (C++ tarafi chirp basina ortalamayi cikarir)
        for r0, v, snr_db in s["targets"]:
            a = noise_amp * 10 ** (snr_db / 20)
            fb = 2 * s["slope"] * r0 / C
            for c in range(s["num_chirps"]):
                rc = r0 + v * c * s["chirp_period"]
                ph = 4 * np.pi * rc / lam
                for rx in range(s["num_rx"]):
                    cube[rx, c] += a * np.exp(1j * (2 * np.pi * fb * t + ph + 0.3 * rx))
        frames.append(cube.astype(np.complex64))
    write_dca1000(path, frames)
    meta = {k: v for k, v in s.items()}
    Path(str(path) + ".json").write_text(json.dumps(meta, indent=2))
    print(f"Sentetik DCA1000 kaydi: {path} ({path.stat().st_size / 1e6:.2f} MB), hedefler: {s['targets']}")


def check(outdir: Path) -> int:
    """radar_realdata ciktisini sentetik gercek degerlerle karsilastirir."""
    rows = list(csv.DictReader(open(outdir / "detections.csv", encoding="utf-8")))
    m = {r["key"]: float(r["value"]) for r in csv.DictReader(open(outdir / "meta.csv", encoding="utf-8"))}
    ok = True
    for r0, v, _ in SYNTH["targets"]:
        best = min(rows, key=lambda d: abs(float(d["range_m"]) - r0) / m["range_bin"]
                   + abs(float(d["velocity_mps"]) - v) / m["vel_bin"], default=None)
        if best is None:
            print(f"  [HATA] {r0} m hedefi bulunamadi")
            ok = False
            continue
        er, ev = float(best["range_m"]) - r0, float(best["velocity_mps"]) - v
        good = abs(er) <= m["range_bin"] and abs(ev) <= m["vel_bin"]
        ok &= good
        print(f"  {'OK  ' if good else 'HATA'} gercek ({r0:.2f} m, {v:+.2f} m/s) -> olculen "
              f"({float(best['range_m']):.2f} m, {float(best['velocity_mps']):+.2f} m/s), SNR {float(best['snr_db']):.1f} dB")
    print(f"Toplam tespit: {len(rows)}; hucre: {m['range_bin']:.3f} m x {m['vel_bin']:.3f} m/s")
    return 0 if ok else 1


def carrada_rd(src: Path, dst: Path) -> None:
    """CARRADA RD matrisi (or. <seq>/range_doppler_numpy/<frame>.npy, 256x64 menzil x Doppler)."""
    a = np.load(src)
    if a.ndim != 2:
        raise ValueError(f"2B RD matrisi bekleniyor, sekil {a.shape}")
    # CARRADA: (menzil, Doppler). C++ CFAR (Doppler, menzil) ister.
    if a.shape[0] > a.shape[1]:
        a = a.T
    np.save(dst, np.ascontiguousarray(a.astype(np.float32)))
    print(f"{src} -> {dst}, sekil {a.shape} (Doppler x menzil)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ti2npy")
    p.add_argument("bin", type=Path)
    p.add_argument("npy", type=Path)
    p.add_argument("--samples", type=int, default=SYNTH["num_samples"])
    p.add_argument("--rx", type=int, default=SYNTH["num_rx"])
    p.add_argument("--chirps", type=int, default=SYNTH["num_chirps"])
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--ntx", type=int, default=1)
    p.add_argument("--tx", type=int, default=0)
    p = sub.add_parser("synth-ti")
    p.add_argument("bin", type=Path)
    p = sub.add_parser("check")
    p.add_argument("outdir", type=Path)
    p = sub.add_parser("carrada-rd")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    a = ap.parse_args()
    if a.cmd == "ti2npy":
        cube = read_dca1000(a.bin, a.samples, a.rx, a.chirps, a.frame, a.ntx, a.tx)
        a.npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(a.npy, cube)
        print(f"{a.bin} cerceve {a.frame} -> {a.npy}, sekil {cube.shape}")
    elif a.cmd == "synth-ti":
        a.bin.parent.mkdir(parents=True, exist_ok=True)
        synth_ti(a.bin)
    elif a.cmd == "check":
        raise SystemExit(check(a.outdir))
    elif a.cmd == "carrada-rd":
        carrada_rd(a.src, a.dst)


if __name__ == "__main__":
    main()
