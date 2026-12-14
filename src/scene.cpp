#include "radar/scene.hpp"
#include "radar/waveform.hpp"

#include <algorithm>

namespace radar {

Eigen::Vector4d propagateCT(const Eigen::Vector4d& x, double w, double dt) {
  Eigen::Vector4d y;
  if (std::abs(w) < 1e-9) {
    y << x(0) + x(1) * dt, x(1), x(2) + x(3) * dt, x(3);
    return y;
  }
  const double s = std::sin(w * dt), c = std::cos(w * dt);
  y(0) = x(0) + (s / w) * x(1) - ((1 - c) / w) * x(3);
  y(1) = c * x(1) - s * x(3);
  y(2) = x(2) + ((1 - c) / w) * x(1) + (s / w) * x(3);
  y(3) = s * x(1) + c * x(3);
  return y;
}

Eigen::Vector4d Target::stateAt(double t) const {
  // t_birth'ten t'ye kadar manevra sinirlarinda parca parca analitik yayilim.
  Eigen::Vector4d x = x0;
  double tc = t_birth;
  std::vector<double> edges;
  for (const auto& m : maneuvers) {
    if (m.t_start > tc && m.t_start < t) edges.push_back(m.t_start);
    if (m.t_end > tc && m.t_end < t) edges.push_back(m.t_end);
  }
  edges.push_back(t);
  std::sort(edges.begin(), edges.end());
  for (double te : edges) {
    if (te <= tc) continue;
    const double mid = 0.5 * (tc + te);
    double w = 0.0;
    for (const auto& m : maneuvers)
      if (mid >= m.t_start && mid < m.t_end) w = m.omega;
    x = propagateCT(x, w, te - tc);
    tc = te;
  }
  return x;
}

Scenario Scenario::airDefenseDefault() {
  Scenario sc;
  auto add = [&](int id, const char* name, double x, double y, double vx, double vy, double rcs,
                 double tb = 0.0, double td = 1e9, std::vector<Maneuver> man = {}) {
    Target t;
    t.id = id;
    t.name = name;
    t.x0 << x, vx, y, vy;
    t.rcs = rcs;
    t.t_birth = tb;
    t.t_death = td;
    t.maneuvers = std::move(man);
    sc.targets.push_back(t);
  };
  const double w6 = deg2rad(6.0);  // ~3.4 g donus (180 m/s'de)
  add(1, "Savas ucagi (manevrali)", -6000, 9000, 170, -60, 3.0, 0, 1e9,
      {{20.0, 35.0, -w6}, {40.0, 55.0, +w6}});
  add(2, "Ucak A (kesisen)", -3000, 5400, 100, 25, 5.0);
  add(3, "Ucak B (kesisen)", 3000, 4800, -100, 45, 5.0);
  add(4, "Kucuk IHA", 1500, 5000, -15, -20, 0.05);
  add(5, "Hizli yaklasan hedef", 1500, 11700, -25, -175, 0.5);
  add(6, "Nakliye ucagi", 4500, 9500, -90, 0, 20.0);
  add(7, "Gec giren hedef", -4500, 10500, 60, -90, 2.0, 15.0);
  return sc;
}

double singlePulseSNR(const RadarParams& p, double range, double rcs) {
  const double G = db2lin(p.gain_db);
  const double lam = p.lambda();
  const double num = p.peak_power * G * G * lam * lam * rcs;
  const double den = std::pow(4 * kPi, 3) * std::pow(range, 4) * kBoltzmann * kT0 *
                     db2lin(p.noise_figure_db) * db2lin(p.losses_db) * p.fs;
  return num / den;
}

ClutterModel ClutterModel::groundAndRain() {
  ClutterModel m;
  m.patches.push_back({"Yer kargasasi", 300.0, 9000.0, deg2rad(-90), deg2rad(90), 50.0, 3.0, 0.0,
                       0.25, -10.0});
  m.patches.push_back({"Yagmur", 6000.0, 8000.0, deg2rad(-15), deg2rad(0), 25.0, 2.0, 12.0, 2.0,
                       -6.0});
  return m;
}


// ------------------------------------------------------------------------------------------
// EchoSimulator
// ------------------------------------------------------------------------------------------
EchoSimulator::EchoSimulator(const RadarParams& p, const ClutterModel& clutter, unsigned seed)
    : p_(p), clutter_(clutter), rng_(seed) {
  pulse_ = makeLFM(p.bandwidth, p.pulse_width, p.fs);
  nfft_ = nextPow2(static_cast<std::size_t>(p.num_samples + p.pulse_samples() - 1));
  plan_ = FFTPlan(nfft_);
  pulse_spec_.assign(nfft_, cf(0, 0));
  std::copy(pulse_.begin(), pulse_.end(), pulse_spec_.begin());
  plan_.forward(pulse_spec_.data());
  freq_.resize(nfft_);
  const double df = p.fs / static_cast<double>(nfft_);
  for (std::size_t i = 0; i < nfft_; ++i)
    freq_[i] = (i < nfft_ / 2 ? double(i) : double(i) - double(nfft_)) * df;
}

cf EchoSimulator::cnormal(std::mt19937_64& rng) {
  std::normal_distribution<float> n(0.0f, std::sqrt(0.5f));
  return cf(n(rng), n(rng));
}

double EchoSimulator::beamVoltage(double off) const {
  // Gauss ana huzme (tek yon guc deseni 3 dB'de 0.5) + -35 dB yan lob tabani
  const double th3 = deg2rad(p_.beamwidth_deg);
  const double v = std::exp(-2.0 * std::log(2.0) * (off / th3) * (off / th3));
  return std::max(v, std::pow(10.0, -35.0 / 20.0));
}

double EchoSimulator::patchBeamFraction(const ClutterPatch& c, double beam_az) const {
  // Huzme guc deseninin yamaya dusen kesri (sayisal integral)
  const double th3 = deg2rad(p_.beamwidth_deg);
  double in = 0.0, all = 0.0;
  const int n = 400;
  for (int i = 0; i < n; ++i) {
    const double off = (-4.0 + 8.0 * (i + 0.5) / n) * th3;
    const double g = std::pow(beamVoltage(off), 2);
    all += g;
    const double az = beam_az + off;
    if (az >= c.az_min && az <= c.az_max) in += g;
  }
  return in / all;
}

std::vector<cd> EchoSimulator::drawAmplitudes(const Scenario& sc, double t) {
  std::normal_distribution<double> n(0.0, std::sqrt(0.5));
  std::vector<cd> a(sc.targets.size(), cd(0, 0));
  for (std::size_t k = 0; k < sc.targets.size(); ++k) {
    const auto& tg = sc.targets[k];
    if (!tg.alive(t)) continue;
    const double snr = singlePulseSNR(p_, rangeOf(tg.stateAt(t)), tg.rcs);
    a[k] = std::sqrt(snr) * cd(n(rng_), n(rng_));  // Swerling 1: |a|^2 ~ ustel(ortalama snr)
  }
  return a;
}

std::vector<BeamCube> EchoSimulator::simulateCPI(const Scenario& sc, double t) {
  const auto amps = drawAmplitudes(sc, t);
  // Huzme basina bagimsiz RNG akisi: sonuc is parcacigi sayisindan bagimsiz ve tekrarlanabilir
  std::vector<std::uint64_t> seeds(p_.num_beams);
  for (auto& s : seeds) s = rng_();
  std::vector<BeamCube> out(p_.num_beams);
#pragma omp parallel for schedule(dynamic, 1)
  for (int b = 0; b < p_.num_beams; ++b) {
    std::mt19937_64 rng(seeds[b]);
    out[b] = simulateBeamAmps(sc, t, b, amps, true, rng);
  }
  return out;
}

BeamCube EchoSimulator::simulateBeam(const Scenario& sc, double t, int beam, bool with_clutter) {
  const auto amps = drawAmplitudes(sc, t);
  std::mt19937_64 rng(rng_());
  return simulateBeamAmps(sc, t, beam, amps, with_clutter, rng);
}

BeamCube EchoSimulator::simulateBeamAmps(const Scenario& sc, double t, int beam,
                                         const std::vector<cd>& amps, bool with_clutter,
                                         std::mt19937_64& rng) const {
  const int P = p_.num_pulses, Ns = p_.num_samples;
  const double T = p_.pri();
  const double th3 = deg2rad(p_.beamwidth_deg);
  const double baz = deg2rad(p_.beam_center_deg(beam));

  BeamCube cube;
  cube.beam = beam;
  cube.az_center = baz;
  cube.sum.resize(P, Ns);
  cube.diff.resize(P, Ns);

  // --- Hedef geometrisi (CPI basinda) ---
  struct TgtGeo { double r0, rdot; cd a_sum, a_diff; };
  std::vector<TgtGeo> geo;
  for (std::size_t k = 0; k < sc.targets.size(); ++k) {
    const auto& tg = sc.targets[k];
    if (!tg.alive(t) || amps[k] == cd(0, 0)) continue;
    const auto s = tg.stateAt(t);
    const double off = wrapAngle(azimuthOf(s) - baz);
    const double v = beamVoltage(off);
    const double ratio = p_.monopulse_slope * off / th3;  // Delta/Sigma (dogrusal bolge)
    geo.push_back({rangeOf(s), rangeRateOf(s), amps[k] * v, amps[k] * v * ratio});
  }

  // --- Kargasa: her menzil hucresi K adet rastgele Doppler bileseninin toplami ---
  // f_k ~ N(f_ortalama, sigma_f^2) -> beklenen spektrum Gauss (taban yok). Uzerine
  // osilator/sistem kararsizligini temsil eden beyaz bir taban (icm_floor_db) eklenir.
  constexpr int K = 16;
  struct PatchState {
    std::vector<float> amp_sum, amp_diff;  // ornek basina genlik
    std::vector<cf> ph_sum, ph_diff;       // Ns*K fazor (genlik dahil)
    std::vector<cf> step;                  // Ns*K darbe basina donus
    float floor_amp;                       // beyaz taban genligi (goreli)
  };
  std::vector<PatchState> ps;
  if (with_clutter) {
    std::normal_distribution<double> n01(0.0, 1.0);
    for (const auto& c : clutter_.patches) {
      const double frac = patchBeamFraction(c, baz);
      if (frac < 1e-6) continue;
      PatchState st;
      const double sf = 2.0 * c.sigma_velocity / p_.lambda();
      const double fd = -2.0 * c.mean_velocity / p_.lambda();
      st.floor_amp = static_cast<float>(std::sqrt(db2lin(clutter_.icm_floor_db)));
      st.amp_sum.assign(Ns, 0.0f);
      st.amp_diff.assign(Ns, 0.0f);
      st.ph_sum.assign(static_cast<std::size_t>(Ns) * K, cf(0, 0));
      st.ph_diff.assign(static_cast<std::size_t>(Ns) * K, cf(0, 0));
      st.step.assign(static_cast<std::size_t>(Ns) * K, cf(1, 0));
      const float ka = 1.0f / std::sqrt(static_cast<float>(K));
      for (int n = 0; n < Ns; ++n) {
        const double R = n * p_.range_bin();
        if (R < c.r_min || R > c.r_max) continue;
        // STC: 1 km altinda alici kazanci menzille azaltilir -> CNR 1 km degerinde sinirli
        const double cnr = db2lin(c.cnr_db_at_1km) * std::pow(std::max(R, 1000.0) / 1000.0, -c.range_exponent);
        // Np adet ust uste binen sacici -> ornek basina giris CNR'si ~ cnr
        const double pw = cnr * frac / p_.pulse_samples();
        st.amp_sum[n] = static_cast<float>(std::sqrt(pw));
        st.amp_diff[n] = static_cast<float>(std::sqrt(pw * db2lin(c.diff_channel_db)));
        for (int k = 0; k < K; ++k) {
          const double f = fd + sf * n01(rng);
          const double w = 2.0 * kPi * f * T;
          st.step[n * K + k] = cf(static_cast<float>(std::cos(w)), static_cast<float>(std::sin(w)));
          st.ph_sum[n * K + k] = ka * cnormal(rng);
          st.ph_diff[n * K + k] = ka * cnormal(rng);
        }
      }
      ps.push_back(std::move(st));
    }
  }

  std::vector<cf> xs(nfft_), xd(nfft_);
  std::vector<cd> tsum(nfft_), tdiff(nfft_);
  const double df = p_.fs / static_cast<double>(nfft_);
  for (int m = 0; m < P; ++m) {
    // 1) Kargasa yansitirligi (zaman bolgesi), sonra FFT
    std::fill(xs.begin(), xs.end(), cf(0, 0));
    std::fill(xd.begin(), xd.end(), cf(0, 0));
    for (auto& st : ps) {
      for (int n = 0; n < Ns; ++n) {
        if (st.amp_sum[n] == 0.0f) continue;
        cf vs(0, 0), vd(0, 0);
        cf* a = &st.ph_sum[static_cast<std::size_t>(n) * K];
        cf* b = &st.ph_diff[static_cast<std::size_t>(n) * K];
        const cf* s = &st.step[static_cast<std::size_t>(n) * K];
        for (int k = 0; k < K; ++k) {
          vs += a[k];
          vd += b[k];
          a[k] *= s[k];
          b[k] *= s[k];
        }
        xs[n] += st.amp_sum[n] * (vs + st.floor_amp * cnormal(rng));
        xd[n] += st.amp_diff[n] * (vd + st.floor_amp * cnormal(rng));
      }
    }
    if (!ps.empty()) { plan_.forward(xs.data()); plan_.forward(xd.data()); }

    // 2) Hedefler: frekans bolgesinde kesirli gecikme (tam, interpolasyonsuz)
    std::fill(tsum.begin(), tsum.end(), cd(0, 0));
    std::fill(tdiff.begin(), tdiff.end(), cd(0, 0));
    for (const auto& g : geo) {
      const double R = g.r0 + g.rdot * m * T;
      const double tau = 2.0 * R / kC;
      const double carrier_cycles = std::fmod(p_.fc * tau, 1.0);
      const cd base = std::polar(1.0, -2.0 * kPi * carrier_cycles);
      const cd step = std::polar(1.0, -2.0 * kPi * df * tau);
      // pozitif frekanslar
      cd ph = base;
      for (std::size_t i = 0; i < nfft_ / 2; ++i) {
        tsum[i] += g.a_sum * ph;
        tdiff[i] += g.a_diff * ph;
        ph *= step;
      }
      // negatif frekanslar: f = (i - N) df
      ph = base * std::polar(1.0, 2.0 * kPi * df * tau * (nfft_ / 2.0));
      for (std::size_t i = nfft_ / 2; i < nfft_; ++i) {
        tsum[i] += g.a_sum * ph;
        tdiff[i] += g.a_diff * ph;
        ph *= step;
      }
    }
    // 3) Dalga sekli spektrumuyla carp, ters FFT, ilk Ns ornegi al, gurultu ekle
    for (std::size_t i = 0; i < nfft_; ++i) {
      xs[i] = pulse_spec_[i] * (xs[i] + cf(tsum[i]));
      xd[i] = pulse_spec_[i] * (xd[i] + cf(tdiff[i]));
    }
    plan_.inverse(xs.data());
    plan_.inverse(xd.data());
    for (int n = 0; n < Ns; ++n) {
      cube.sum(m, n) = xs[n] + cnormal(rng);
      cube.diff(m, n) = xd[n] + cnormal(rng);
    }
  }
  return cube;
}

}  // namespace radar
