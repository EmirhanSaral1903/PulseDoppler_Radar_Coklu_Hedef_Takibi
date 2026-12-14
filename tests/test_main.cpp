// Birim ve dogrulama testleri (bagimliliksiz mini test cercevesi).
#include "radar/cfar.hpp"
#include "radar/fft.hpp"
#include "radar/npy.hpp"
#include "radar/processing.hpp"
#include "radar/scene.hpp"
#include "radar/tracking/hungarian.hpp"
#include "radar/tracking/metrics.hpp"
#include "radar/tracking/tracker.hpp"
#include "radar/waveform.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <map>
#include <numeric>
#include <random>

using namespace radar;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                                              \
  do {                                                                \
    if (cond) { ++g_pass; }                                           \
    else {                                                            \
      ++g_fail;                                                       \
      std::printf("  [HATA] %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
      std::printf(__VA_ARGS__);                                       \
      std::printf("\n");                                              \
    }                                                                 \
  } while (0)

static void run(const char* name, const std::function<void()>& fn) {
  const int f0 = g_fail;
  fn();
  std::printf("%s %s\n", g_fail == f0 ? "[ OK ]" : "[FAIL]", name);
}

static double pslrDb(const std::vector<float>& mag2, int peak) {
  // Ana lobun ilk sifirlarini bul, disaridaki en buyuk yan lob
  int l = peak, r = peak;
  while (l > 0 && mag2[l - 1] < mag2[l]) --l;
  while (r + 1 < (int)mag2.size() && mag2[r + 1] < mag2[r]) ++r;
  float side = 0;
  for (int i = 0; i < (int)mag2.size(); ++i)
    if (i < l || i > r) side = std::max(side, mag2[i]);
  return lin2db(side / mag2[peak]);
}

int main() {
  std::mt19937_64 rng(1);
  std::normal_distribution<float> nf(0.f, 1.f);

  run("FFT == naive DFT (N=8..2048), ters donusum", [&] {
    for (std::size_t n : {8u, 64u, 256u, 2048u}) {
      std::vector<cf> x(n);
      for (auto& v : x) v = cf(nf(rng), nf(rng));
      auto y = x;
      FFTPlan(n).forward(y.data());
      const auto ref = dftNaive(x);
      double err = 0, nrm = 0;
      for (std::size_t i = 0; i < n; ++i) { err += std::norm(y[i] - ref[i]); nrm += std::norm(ref[i]); }
      CHECK(std::sqrt(err / nrm) < 1e-5, "N=%zu bagil hata %g", n, std::sqrt(err / nrm));
      FFTPlan(n).inverse(y.data());
      double e2 = 0;
      for (std::size_t i = 0; i < n; ++i) e2 += std::norm(y[i] - x[i]);
      CHECK(std::sqrt(e2 / n) < 1e-5, "ters donusum hatasi %g", std::sqrt(e2 / n));
    }
  });

  run("Uyumlu filtre: tepe konumu, kazanc ve PSLR (rect ~ -13.3 dB, Taylor < -30 dB)", [&] {
    RadarParams p;
    const auto s = makeLFM(p.bandwidth, p.pulse_width, p.fs);
    for (std::string win : {"rect", "taylor"}) {
      MatchedFilter mf(s, 2048, win);
      std::vector<cf> x(2048, cf(0, 0));
      const int d = 300;
      for (std::size_t i = 0; i < s.size(); ++i) x[d + i] = s[i];
      mf.plan.forward(x.data());
      for (std::size_t i = 0; i < x.size(); ++i) x[i] *= mf.freq_response[i];
      // PSLR icin 8x asiri ornekleme (spektrumu sifirla doldur): 1.25 ornek/cozunurlukte
      // yan lob tepeleri ornek noktalarina denk gelmez.
      const std::size_t N = x.size(), U = 8;
      std::vector<cf> y(N * U, cf(0, 0));
      std::copy(x.begin(), x.begin() + N / 2, y.begin());
      std::copy(x.begin() + N / 2, x.end(), y.end() - N / 2);
      FFTPlan(N * U).inverse(y.data());
      std::vector<float> m2u(y.size());
      for (std::size_t i = 0; i < y.size(); ++i) m2u[i] = std::norm(y[i]);
      const int pku = static_cast<int>(std::max_element(m2u.begin(), m2u.end()) - m2u.begin());
      mf.plan.inverse(x.data());
      std::vector<float> m2(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) m2[i] = std::norm(x[i]);
      const int pk = static_cast<int>(std::max_element(m2.begin(), m2.end()) - m2.begin());
      CHECK(pk == d, "tepe %d, beklenen %d", pk, d);
      const double gain = lin2db(m2[pk]);  // giris genligi 1, gurultu varyansi 1 kabulu
      CHECK(std::abs(gain - mf.peak_gain_db) < 0.05, "kazanc %.2f vs %.2f", gain, mf.peak_gain_db);
      const double ps = pslrDb(m2u, pku);
      if (win == "rect") {
        CHECK(std::abs(gain - lin2db(s.size())) < 0.05, "rect kazanc %.2f, beklenen %.2f", gain, lin2db(s.size()));
        CHECK(ps < -12.5 && ps > -14.5, "rect PSLR %.2f dB", ps);
      } else {
        CHECK(ps < -30.0, "taylor PSLR %.2f dB", ps);
      }
      std::printf("       %-6s: kazanc %.2f dB, PSLR %.2f dB\n", win.c_str(), gain, ps);
    }
  });

  run("Uctan uca tek hedef: menzil/hiz/aci kestirimi (kargasasiz)", [&] {
    RadarParams p;
    Scenario sc;
    Target t;
    t.id = 1;
    t.rcs = 50.0;
    const double r0 = 7432.3, az0 = deg2rad(3.1), v = -123.4;  // radyal hiz
    t.x0 << r0 * std::sin(az0), v * std::sin(az0), r0 * std::cos(az0), v * std::cos(az0);
    sc.targets.push_back(t);
    EchoSimulator sim(p, ClutterModel{}, 11);
    SignalProcessor sp(p);
    const int beam = 6;  // merkez +2.5 deg
    double er = 0, ev = 0, ea = 0;
    int n = 0;
    for (int k = 0; k < 10; ++k) {
      const auto cube = sim.simulateBeam(sc, 0.0, beam, false);
      const auto rd = sp.process(cube);
      const auto cr = runCfar(rd.power, CfarConfig{});
      auto dets = extractDetections(rd, cr, sp, beam, deg2rad(p.beam_center_deg(beam)), 0.0);
      if (dets.empty()) continue;
      const auto best = *std::max_element(dets.begin(), dets.end(), [](auto& a, auto& b) { return a.snr_db < b.snr_db; });
      const double rmid = r0 + v * 0.0;  // menzil CPI basinda tanimli
      er += std::pow(best.range - rmid, 2);
      ev += std::pow(best.range_rate - v, 2);
      ea += std::pow(best.azimuth - az0, 2);
      ++n;
    }
    CHECK(n >= 8, "yalniz %d/10 tespit", n);
    er = std::sqrt(er / n); ev = std::sqrt(ev / n); ea = rad2deg(std::sqrt(ea / n));
    std::printf("       RMS hata: menzil %.2f m, hiz %.3f m/s, azimut %.3f deg (n=%d)\n", er, ev, ea, n);
    CHECK(er < 4.0, "menzil RMS %.2f m", er);
    CHECK(ev < 1.0, "hiz RMS %.2f m/s", ev);
    CHECK(ea < 0.3, "azimut RMS %.3f deg", ea);
  });

  run("CFAR: ampirik Pfa teoriye uyuyor (CA 2B ve OS)", [&] {
    std::exponential_distribution<float> ex(1.0f);
    for (auto type : {CfarType::CA, CfarType::OS, CfarType::CA}) {
      static int pass = 0;
      CfarConfig c;
      c.type = type;
      if (pass++ == 2) { c.train_doppler = 3; c.guard_doppler = 1; }  // 2B CA
      c.pfa = 1e-3;
      long fa = 0, cells = 0;
      for (int trial = 0; trial < 20; ++trial) {
        FMatRM pw(64, 800);
        for (int i = 0; i < pw.size(); ++i) pw.data()[i] = ex(rng);
        const auto r = runCfar(pw, c);
        fa += r.num_detections;
        for (int i = 0; i < r.threshold.size(); ++i) cells += std::isfinite(r.threshold.data()[i]);
      }
      const double pfa = double(fa) / cells;
      std::printf("       %s: ampirik Pfa = %.2e (hedef 1e-3, %ld hucre)\n", type == CfarType::OS ? "OS (menzil)" : (c.train_doppler ? "CA (2B)" : "CA (menzil)"), pfa, cells);
      CHECK(pfa > 0.8e-3 && pfa < 1.25e-3, "Pfa %.3e", pfa);
    }
    CHECK(std::abs(caAlpha(16, 1e-6) - 16 * (std::pow(1e-6, -1.0 / 16) - 1)) < 1e-12, "caAlpha");
    CHECK(std::abs(osPfa(24, 18, osAlpha(24, 18, 1e-6)) - 1e-6) < 1e-9, "osAlpha tersi");
  });

  run("MTI hiz cevabi: DC centigi ve gecirme bandi", [&] {
    RadarParams p;
    SignalProcessor sp(p);
    const auto r = sp.mtiVelocityResponseDb({0.0, 0.5, 30.0, 100.0});
    const double ideal = lin2db(p.num_pulses) + windowSnrLossDb(makeWindow(p.doppler_window, p.num_pulses));
    std::printf("       0 m/s: %.1f dB, 0.5 m/s: %.1f dB, 30 m/s: %.1f dB (ideal %.1f dB)\n", r[0], r[1], r[2], ideal);
    CHECK(r[0] < -100.0, "DC bastirma yetersiz: %.1f dB", r[0]);
    CHECK(r[2] > ideal - 4.0, "gecirme bandi kaybi: %.1f dB", r[2]);
    p.mti = "3pulse";
    SignalProcessor sp3(p);
    const auto r3 = sp3.mtiVelocityResponseDb({30.0});
    std::printf("       3 darbeli MTI, 30 m/s: %.1f dB (PRF=10 kHz'de genis centik)\n", r3[0]);
    CHECK(r3[0] < ideal - 15.0, "3 darbeli MTI beklenenden genis gecirgen");
  });

  run("Macar algoritmasi == kaba kuvvet (rastgele 6x6 ve 4x7)", [&] {
    std::uniform_real_distribution<double> U(0, 10);
    for (int trial = 0; trial < 50; ++trial) {
      const int n = 6;
      Eigen::MatrixXd C(n, n);
      for (int i = 0; i < n * n; ++i) C.data()[i] = U(rng);
      double hc;
      trk::hungarian(C, &hc);
      std::vector<int> perm(n);
      std::iota(perm.begin(), perm.end(), 0);
      double best = 1e18;
      do {
        double s = 0;
        for (int i = 0; i < n; ++i) s += C(i, perm[i]);
        best = std::min(best, s);
      } while (std::next_permutation(perm.begin(), perm.end()));
      CHECK(std::abs(hc - best) < 1e-9, "%f vs %f", hc, best);
    }
    Eigen::MatrixXd R(7, 4);
    for (int i = 0; i < 28; ++i) R.data()[i] = U(rng);
    const auto a = trk::hungarian(R);
    int assigned = 0;
    for (int v : a) assigned += v >= 0;
    CHECK(assigned == 4, "dikdortgen atama %d", assigned);
  });

  run("Ki-kare ters CDF ve OSPA", [&] {
    CHECK(std::abs(trk::chi2inv(0.999, 3) - 16.266) < 0.01, "%f", trk::chi2inv(0.999, 3));
    CHECK(std::abs(trk::chi2inv(0.95, 2) - 5.991) < 0.01, "%f", trk::chi2inv(0.95, 2));
    std::vector<Eigen::Vector2d> X = {{0, 0}, {100, 0}}, Y = {{3, 4}};
    // bir eslesme 5 m, bir kardinalite cezasi c: sqrt((25 + c^2)/2)
    const double o = trk::ospa(X, Y, 50, 2);
    CHECK(std::abs(o - std::sqrt((25 + 2500) / 2.0)) < 1e-9, "OSPA %f", o);
  });

  run("EKF tutarliligi: NEES ~ 4 (CV hedef, kutupsal + Doppler olcum)", [&] {
    std::normal_distribution<double> n01(0, 1);
    double nees = 0;
    int cnt = 0;
    const int runs = 50, steps = 40;
    for (int r = 0; r < runs; ++r) {
      Eigen::Vector4d s(-3000, 120, 6000, -40);
      trk::Measurement m;
      m.R = trk::Mat3::Zero();
      m.R(0, 0) = 25; m.R(1, 1) = std::pow(deg2rad(0.3), 2); m.R(2, 2) = 0.25;
      auto meas = [&](const Eigen::Vector4d& x) {
        m.z << rangeOf(x) + 5 * n01(rng), azimuthOf(x) + deg2rad(0.3) * n01(rng), rangeRateOf(x) + 0.5 * n01(rng);
        return m;
      };
      trk::Vec4 x0;
      trk::Mat4 P0;
      trk::initFromMeasurement(meas(s), 250, x0, P0);
      const double q = 0.5;
      trk::IMM f({trk::MotionModel::CV(q)}, Eigen::MatrixXd::Identity(1, 1), x0, P0);
      std::normal_distribution<double> acc(0, std::sqrt(q));
      for (int k = 1; k <= steps; ++k) {
        // Gercek: CV + ayrik beyaz ivme (modelle tutarli)
        const trk::Mat4 Q = trk::MotionModel::CV(q).Q(1.0);
        Eigen::LLT<trk::Mat4> llt(Q);
        Eigen::Vector4d w(n01(rng), n01(rng), n01(rng), n01(rng));
        s = trk::MotionModel::CV(q).F(1.0) * s + llt.matrixL() * w;
        f.predict(1.0);
        f.update(meas(s));
        if (k > 5) {
          const trk::Vec4 e = s - f.x();
          nees += e.dot(f.P().ldlt().solve(e));
          ++cnt;
        }
      }
    }
    nees /= cnt;
    std::printf("       ortalama NEES = %.2f (beklenen 4, %d ornek)\n", nees, cnt);
    CHECK(nees > 3.3 && nees < 4.9, "NEES %.2f", nees);
  });

  run("IMM: donus sirasinda CT model olasiligi artar, RMSE < EKF", [&] {
    std::normal_distribution<double> n01(0, 1);
    Target tg;
    tg.x0 << -4000, 180, 8000, 0;
    tg.maneuvers = {{15, 30, deg2rad(-6)}};
    trk::Measurement m;
    m.R = trk::Mat3::Zero();
    m.R(0, 0) = 25; m.R(1, 1) = std::pow(deg2rad(0.2), 2); m.R(2, 2) = 0.25;
    auto meas = [&](double t) {
      const auto x = tg.stateAt(t);
      m.z << rangeOf(x) + 5 * n01(rng), azimuthOf(x) + deg2rad(0.2) * n01(rng), rangeRateOf(x) + 0.5 * n01(rng);
      return m;
    };
    trk::Vec4 x0;
    trk::Mat4 P0;
    trk::initFromMeasurement(meas(0), 250, x0, P0);
    Eigen::MatrixXd tpm = Eigen::MatrixXd::Constant(3, 3, 0.05);
    tpm.diagonal().setConstant(0.9);
    trk::IMM imm({trk::MotionModel::CV(0.5), trk::MotionModel::CT(deg2rad(5), 1.0), trk::MotionModel::CT(deg2rad(-5), 1.0)},
                 tpm, x0, P0);
    trk::IMM ekf({trk::MotionModel::CV(4.0)}, Eigen::MatrixXd::Identity(1, 1), x0, P0);
    double se_imm = 0, se_ekf = 0, mu_turn = 0;
    int n = 0, nt = 0;
    for (int k = 1; k <= 40; ++k) {
      const auto z = meas(k);
      imm.predict(1); imm.update(z);
      ekf.predict(1); ekf.update(z);
      const auto s = tg.stateAt(k);
      if (k > 5) {
        se_imm += std::pow(imm.x()(0) - s(0), 2) + std::pow(imm.x()(2) - s(2), 2);
        se_ekf += std::pow(ekf.x()(0) - s(0), 2) + std::pow(ekf.x()(2) - s(2), 2);
        ++n;
      }
      if (k >= 19 && k <= 29) { mu_turn += imm.mu()(2); ++nt; }
    }
    mu_turn /= nt;
    const double ri = std::sqrt(se_imm / n), re = std::sqrt(se_ekf / n);
    std::printf("       donuste ortalama mu(CT-) = %.2f, RMSE IMM %.1f m, EKF %.1f m\n", mu_turn, ri, re);
    CHECK(mu_turn > 0.5, "mu(CT-) %.2f", mu_turn);
    CHECK(ri < re, "IMM %.1f >= EKF %.1f", ri, re);
  });

  run("Izleyici: iki capraz hedef, GNN ve JPDA kimlik korur", [&] {
    std::normal_distribution<double> n01(0, 1);
    for (auto assoc : {trk::Association::GNN, trk::Association::JPDA}) {
      trk::TrackerConfig cfg;
      cfg.assoc = assoc;
      cfg.clutter_density = 1e-7;
      trk::Tracker tr(cfg);
      std::vector<Target> tg(2);
      tg[0].x0 << -3000, 100, 5400, 25;
      tg[1].x0 << 3000, -100, 4800, 45;
      std::map<int, int> first_id;
      int switches = 0;
      for (int k = 0; k < 50; ++k) {
        std::vector<trk::Measurement> z;
        for (auto& t : tg) {
          const auto x = t.stateAt(k);
          trk::Measurement m;
          m.R = trk::Mat3::Zero();
          m.R(0, 0) = 25; m.R(1, 1) = std::pow(deg2rad(0.25), 2); m.R(2, 2) = 0.36;
          m.z << rangeOf(x) + 5 * n01(rng), azimuthOf(x) + deg2rad(0.25) * n01(rng), rangeRateOf(x) + 0.6 * n01(rng);
          z.push_back(m);
        }
        tr.step(k, z);
        if (k < 5) continue;
        for (int i = 0; i < 2; ++i) {
          const auto x = tg[i].stateAt(k);
          int best = -1;
          double bd = 1e9;
          for (const auto& t : tr.tracks()) {
            if (t.status != trk::TrackStatus::Confirmed) continue;
            // Kesisme aninda konumlar ayni olabilir: hiz farkini da hesaba kat (1 m/s ~ 10 m)
            const Eigen::Vector4d e = t.filter.x() - x;  // auto: Eigen ifadesi gecici nesneye baglanir!
            const double d = std::hypot(e(0), e(2)) + 10.0 * std::hypot(e(1), e(3));
            if (d < bd) { bd = d; best = t.id; }
          }
          if (!first_id.count(i)) first_id[i] = best;
          else if (first_id[i] != best) { ++switches; first_id[i] = best; }
        }
      }
      CHECK(switches == 0, "%s: %d kimlik degisimi", assoc == trk::Association::GNN ? "GNN" : "JPDA", switches);
    }
  });

  run("NPY yaz/oku gidis-donus", [&] {
    FMatRM m(3, 5);
    for (int i = 0; i < 15; ++i) m.data()[i] = i * 0.5f;
    const std::string path = (std::filesystem::temp_directory_path() / "radar_test.npy").string();
    npy::saveMatrix(path, m);
    const auto a = npy::load(path);
    CHECK(a.descr == "<f4" && a.shape.size() == 2 && a.shape[0] == 3 && a.shape[1] == 5, "baslik");
    CHECK(reinterpret_cast<const float*>(a.bytes.data())[7] == 3.5f, "veri");
  });

  std::printf("\n%d kontrol gecti, %d basarisiz\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
