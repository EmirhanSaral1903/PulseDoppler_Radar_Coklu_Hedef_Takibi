// Performans olcumu ve gercek zamanli butce analizi.
// Her asama tekrarli olculur (ortalama, medyan, p95). Tek cekirdek ve tum cekirdekler.
// Butce: bir CPI'in tum huzme ve kanallarinin islenmesi CPI suresinden kisa olmali
// (akan veri / streaming kosulu).
#include "radar/cfar.hpp"
#include "radar/processing.hpp"
#include "radar/scene.hpp"
#include "radar/tracking/tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>

#ifdef RADAR_HAVE_OPENMP
#include <omp.h>
#endif

using namespace radar;
namespace fs = std::filesystem;

namespace {

struct Stat { double mean, median, p95; };

Stat timeIt(const std::function<void()>& fn, int reps) {
  for (int i = 0; i < std::max(2, reps / 10); ++i) fn();  // isinma
  std::vector<double> t(reps);
  for (int i = 0; i < reps; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    t[i] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::sort(t.begin(), t.end());
  double s = 0;
  for (double v : t) s += v;
  return {s / reps, t[reps / 2], t[std::min(reps - 1, static_cast<int>(0.95 * reps))]};
}

int maxThreads() {
#ifdef RADAR_HAVE_OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}
void setThreads(int n) {
#ifdef RADAR_HAVE_OPENMP
  omp_set_num_threads(n);
#else
  (void)n;
#endif
}

double fftFlops(double n) { return 5.0 * n * std::log2(n); }

}  // namespace

int main(int argc, char** argv) {
  std::string out = argc > 1 ? argv[1] : "outputs";
  const int reps = argc > 2 ? std::stoi(argv[2]) : 200;
  fs::create_directories(out);
  RadarParams p;
  const Scenario sc = Scenario::airDefenseDefault();
  EchoSimulator sim(p, ClutterModel::groundAndRain(), 3);
  SignalProcessor sp(p);
  const BeamCube cube = sim.simulateBeam(sc, 10.0, 4, true);
  CfarConfig ca;
  CfarConfig os = ca;
  os.type = CfarType::OS;

  const int P = p.num_pulses, Nr = p.num_range_bins(), Nd = p.num_doppler_bins();
  const double nfft = static_cast<double>(sp.matchedFilter().nfft);
  const double cpi = p.cpi_time();
  const int nthr_max = maxThreads();

  std::ofstream csv(fs::path(out) / "benchmark.csv");
  csv << "stage,threads,mean_us,median_us,p95_us,gflops\n";

  std::printf("=== Performans olcumu (%d tekrar) ===\n", reps);
  std::printf("Veri kubu: %d darbe x %d ornek (kompleks float), FFT boyu %d, RD harita %d x %d\n", P,
              p.num_samples, static_cast<int>(nfft), Nd, Nr);
  std::printf("CPI suresi = %.3f ms, huzme sayisi = %d, kanal = 2 (Sigma, Delta)\n", cpi * 1e3, p.num_beams);
  const double sps = 2.0 * p.num_beams * p.num_samples * p.prf;  // kompleks ornek / s
  std::printf("Giris veri hizi = %.0f MS/s kompleks = %.0f MB/s (%d huzme x 2 kanal x %d ornek x PRF)\n\n", sps / 1e6,
              sps * 8 / 1e6, p.num_beams, p.num_samples);

  // Makine durumu referansi: 1e8 bagimli cift-hassasiyetli toplama (gecikme sinirli).
  // Modern bir masaustu cekirdekte ~0.1-0.3 s; daha uzunsa CPU kisitli/yuklu demektir.
  {
    volatile double acc = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100000000; ++i) acc = acc + 1.0;
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("CPU referansi: 1e8 bagimli toplama = %.3f s (%d mantiksal cekirdek)\n\n", dt, nthr_max);
    csv << "cpu_reference_1e8_adds_s," << nthr_max << ',' << dt * 1e6 << ",,,\n";
  }

  std::vector<int> thread_set = {1};
  if (nthr_max > 1) thread_set.push_back(nthr_max);

  for (int nt : thread_set) {
    setThreads(nt);
    std::printf("--- %d is parcacigi ---\n", nt);
    std::printf("%-34s %10s %10s %10s %8s\n", "Asama (tek huzme, tek kanal)", "ort[us]", "medyan", "p95", "GFLOP/s");
    CMatRM pc, mt, rd;
    FMatRM pw;
    auto report = [&](const char* name, const Stat& s, double flops) {
      const double gf = flops > 0 ? flops / s.mean / 1e9 : 0.0;
      std::printf("%-34s %10.1f %10.1f %10.1f %8.2f\n", name, s.mean * 1e6, s.median * 1e6, s.p95 * 1e6, gf);
      csv << name << ',' << nt << ',' << s.mean * 1e6 << ',' << s.median * 1e6 << ',' << s.p95 * 1e6 << ',' << gf
          << '\n';
    };
    const double pc_flops = P * (2 * fftFlops(nfft) + 6 * nfft);
    report("Darbe sikistirma (FFT-MF-IFFT)", timeIt([&] { pc = sp.pulseCompress(cube.sum); }, reps), pc_flops);
    report("MTI (DC izdusumu)", timeIt([&] { mt = sp.mti(pc); }, reps), 16.0 * P * Nr);
    report("Kose donusu + Doppler FFT", timeIt([&] { rd = sp.doppler(mt); }, reps), Nr * fftFlops(Nd));
    report("Guc |x|^2", timeIt([&] { pw = SignalProcessor::power(rd); }, reps), 3.0 * Nd * Nr);
    CfarResult cr;
    report("CA-CFAR menzil (integral goruntu)", timeIt([&] { cr = runCfar(pw, ca); }, reps), 0);
    report("OS-CFAR menzil (nth_element)", timeIt([&] { runCfar(pw, os); }, reps), 0);
    RDMap full = sp.process(cube);
    CfarResult crf = runCfar(full.power, ca);
    report("Tespit cikarimi + monopuls", timeIt([&] { extractDetections(full, crf, sp, 4, 0.0, 0.0); }, reps), 0);

    // Tam zincir: bir huzme (Sigma+Delta) ve tum CPI (tum huzmeler)
    const Stat beam = timeIt([&] {
      RDMap r = sp.process(cube);
      CfarResult c = runCfar(r.power, ca);
      extractDetections(r, c, sp, 4, 0.0, 0.0);
    }, std::max(20, reps / 4));
    report("TAM ZINCIR: 1 huzme (Sigma+Delta)", beam, 2 * pc_flops + 2 * Nr * fftFlops(Nd));
    const double per_cpi = beam.mean * p.num_beams;
    const double util = per_cpi / cpi;
    std::printf("\n>> CPI basina islem (%d huzme): %.2f ms  |  CPI = %.2f ms  |  doluluk = %%%.0f  -> %s\n",
                p.num_beams, per_cpi * 1e3, cpi * 1e3, util * 100.0,
                util < 1.0 ? "GERCEK ZAMANLI (surekli akista)" : "gercek zamanli DEGIL (surekli akista)");
    std::printf(">> Tarama periyodu %.1f s icinde tek CPI isleniyorsa doluluk = %%%.3f\n\n", p.frame_period,
                100.0 * per_cpi / p.frame_period);
    csv << "CPI_all_beams," << nt << ',' << per_cpi * 1e6 << ",,,\n";
    csv << "CPI_budget," << nt << ',' << cpi * 1e6 << ",,,\n";
  }
  setThreads(nthr_max);

  // ---- Gercekci yerlesim: CPI'in huzmeleri is parcaciklarina dagitilir (dis paralellik) ----
  {
    std::vector<BeamCube> cubes;
    for (int bm = 0; bm < p.num_beams; ++bm) cubes.push_back(sim.simulateBeam(sc, 10.0, bm, true));
    const Stat s = timeIt([&] {
#pragma omp parallel for schedule(dynamic, 1)
      for (int bm = 0; bm < p.num_beams; ++bm) {
        RDMap r = sp.process(cubes[bm]);  // ic paralel bolgeler ic ice olmadigindan seri calisir
        CfarResult c = runCfar(r.power, ca);
        extractDetections(r, c, sp, bm, 0.0, 0.0);
      }
    }, std::max(10, reps / 10));
    // Gereksinim: CPI basina FLOP (FFT 5NlogN, karmasik carpim 6 FLOP)
    const double flop_cpi = p.num_beams * 2.0 * (P * (2 * fftFlops(nfft) + 6 * nfft) + Nr * fftFlops(Nd));
    const double req_gflops = flop_cpi / cpi / 1e9;
    const double ach_gflops = flop_cpi / s.mean / 1e9;
    std::printf("=== CPI (tum huzmeler paralel, %d is parcacigi) ===\n", nthr_max);
    std::printf("Sure: ort %.2f ms, p95 %.2f ms | CPI %.2f ms | doluluk %%%.0f\n", s.mean * 1e3, s.p95 * 1e3, cpi * 1e3,
                100.0 * s.mean / cpi);
    std::printf("Surekli akis icin gereken: %.1f GFLOP/s, elde edilen: %.2f GFLOP/s -> gercek zamanda islenebilen "
                "huzme sayisi ~ %.1f / %d\n",
                req_gflops, ach_gflops, p.num_beams * cpi / s.mean, p.num_beams);
    std::printf("Arama zamanlamasi (tarama basina 1 CPI, %.1f s): doluluk %%%.2f -> %s\n\n", p.frame_period,
                100.0 * s.mean / p.frame_period, s.mean < p.frame_period ? "gercek zamanli" : "DEGIL");
    csv << "CPI_all_beams_parallel," << nthr_max << ',' << s.mean * 1e6 << ',' << s.median * 1e6 << ',' << s.p95 * 1e6
        << ',' << ach_gflops << '\n';
    csv << "required_streaming_gflops,0," << req_gflops << ",,,\n";
  }

  // ---- Takip olceklenebilirligi ----
  std::printf("=== Takip adimi suresi (hedef sayisina gore) ===\n");
  std::printf("%8s %12s %12s %12s %12s\n", "hedef", "EKF+GNN", "IMM+GNN", "EKF+JPDA", "IMM+JPDA");
  std::mt19937_64 rng(5);
  std::normal_distribution<double> n01(0, 1);
  std::uniform_real_distribution<double> U(0, 1);
  for (int ntg : {5, 10, 20, 50, 100}) {
    std::printf("%8d", ntg);
    // Rastgele hedefler (sektor icinde, 2-11 km)
    std::vector<Eigen::Vector4d> tg(ntg);
    for (auto& s : tg) {
      const double r = 2000 + 9000 * U(rng), az = deg2rad(-25 + 50 * U(rng));
      const double sp_ = 50 + 200 * U(rng), hd = 2 * kPi * U(rng);
      s << r * std::sin(az), sp_ * std::sin(hd), r * std::cos(az), sp_ * std::cos(hd);
    }
    for (auto assoc : {trk::Association::GNN, trk::Association::JPDA})
      for (bool imm : {false, true}) {
        trk::TrackerConfig cfg;
        cfg.assoc = assoc;
        cfg.use_imm = imm;
        cfg.max_range = 1e6;
        cfg.max_abs_azimuth = kPi;
        cfg.clutter_density = 1e-7;
        trk::Tracker tracker(cfg);
        double tt = 0;
        int cnt = 0;
        for (int k = 0; k < 15; ++k) {
          std::vector<trk::Measurement> z;
          for (const auto& s0 : tg) {
            const Eigen::Vector4d s = propagateCT(s0, 0.0, k * 1.0);
            trk::Measurement m;
            m.R = trk::Mat3::Zero();
            m.R(0, 0) = 25; m.R(1, 1) = std::pow(deg2rad(0.2), 2); m.R(2, 2) = 0.25;
            m.z << rangeOf(s) + 5 * n01(rng), azimuthOf(s) + deg2rad(0.2) * n01(rng), rangeRateOf(s) + 0.5 * n01(rng);
            z.push_back(m);
          }
          // Birkac yanlis alarm
          for (int c = 0; c < 3; ++c) {
            trk::Measurement m;
            m.R = trk::Mat3::Zero();
            m.R(0, 0) = 25; m.R(1, 1) = std::pow(deg2rad(0.2), 2); m.R(2, 2) = 0.25;
            m.z << 1000 + 11000 * U(rng), deg2rad(-30 + 60 * U(rng)), -250 + 500 * U(rng);
            z.push_back(m);
          }
          tracker.step(k * 1.0, z);
          if (k >= 5) { tt += tracker.lastStepSeconds(); ++cnt; }
        }
        const double us = tt / cnt * 1e6;
        std::printf(" %12.1f", us);
        csv << "track_" << tracker.name() << "_N" << ntg << ",1," << us << ",,,\n";
      }
    std::printf("  [us]\n");
  }
  std::printf("\nSonuclar: %s/benchmark.csv\n", out.c_str());
  return 0;
}
