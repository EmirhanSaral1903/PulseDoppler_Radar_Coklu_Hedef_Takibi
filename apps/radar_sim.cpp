// Uctan uca pulse-Doppler radar simulasyonu:
//   ham eko (hedef + kargasa + gurultu) -> darbe sikistirma -> MTI -> Doppler -> CFAR ->
//   tespit cikarimi (monopuls) -> cok hedef takibi (EKF/IMM x GNN/JPDA) -> degerlendirme.
// Ciktilar (CSV + NPY) python/visualize.py ile cizilir.
#include "radar/cfar.hpp"
#include "radar/npy.hpp"
#include "radar/processing.hpp"
#include "radar/scene.hpp"
#include "radar/tracking/metrics.hpp"
#include "radar/tracking/tracker.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

using namespace radar;
namespace fs = std::filesystem;

namespace {

struct Args {
  int frames = 60;
  unsigned seed = 7;
  int mc = 1;
  int snapshot_frame = 28;
  std::string out = "outputs/run";
  std::string cfar = "ca";
  std::string mti = "dc";
  double pfa = 1e-6;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Eksik deger: " + k);
      return argv[++i];
    };
    if (k == "--frames") a.frames = std::stoi(next());
    else if (k == "--seed") a.seed = static_cast<unsigned>(std::stoul(next()));
    else if (k == "--mc") a.mc = std::stoi(next());
    else if (k == "--snapshot") a.snapshot_frame = std::stoi(next());
    else if (k == "--out") a.out = next();
    else if (k == "--cfar") a.cfar = next();
    else if (k == "--mti") a.mti = next();
    else if (k == "--pfa") a.pfa = std::stod(next());
    else if (k == "-h" || k == "--help") {
      std::cout << "radar_sim [--frames N] [--seed S] [--mc K] [--out DIR] [--cfar ca|os|go]\n"
                   "          [--mti none|2pulse|3pulse|dc] [--pfa P] [--snapshot F]\n";
      std::exit(0);
    } else throw std::runtime_error("Bilinmeyen arguman: " + k);
  }
  return a;
}

void printBudget(const RadarParams& p, const SignalProcessor& sp) {
  const double snr10 = singlePulseSNR(p, 10e3, 1.0);
  const double comp = sp.matchedFilter().peak_gain_db;
  const double dop = lin2db(sp.mtiOutputPulses()) +
                     windowSnrLossDb(makeWindow(p.doppler_window, sp.mtiOutputPulses()));
  std::printf("=== Radar parametreleri ===\n");
  std::printf("fc = %.2f GHz, lambda = %.3f m, B = %.1f MHz, Tp = %.1f us, TB = %.0f\n", p.fc / 1e9,
              p.lambda(), p.bandwidth / 1e6, p.pulse_width * 1e6, p.time_bandwidth());
  std::printf("PRF = %.1f kHz, N = %d darbe, CPI = %.2f ms, fs = %.1f MHz\n", p.prf / 1e3, p.num_pulses,
              p.cpi_time() * 1e3, p.fs / 1e6);
  std::printf("Menzil cozunurlugu = %.2f m (hucre %.2f m), belirsiz menzil = %.1f km, enstrumante = %.2f km\n",
              p.range_resolution(), p.range_bin(), p.max_unambiguous_range() / 1e3,
              p.max_instrumented_range() / 1e3);
  std::printf("Hiz hucresi = %.2f m/s, belirsiz hiz = +-%.1f m/s\n", p.velocity_bin(), p.max_unambiguous_velocity());
  std::printf("Huzme = %.1f deg x %d (sektor +-%.0f deg), es zamanli DBF alici huzmeleri\n", p.beamwidth_deg,
              p.num_beams, p.sector_half_deg());
  std::printf("SNR butcesi (1 m^2, 10 km): tek darbe %.1f dB + sikistirma %.1f dB + Doppler %.1f dB = %.1f dB\n",
              lin2db(snr10), comp, dop, lin2db(snr10) + comp + dop);
  std::printf("MTI = %s, Doppler penceresi = %s, menzil penceresi = %s\n\n", p.mti.c_str(),
              p.doppler_window.c_str(), p.range_window.c_str());
}

trk::Measurement toMeas(const Detection& d) {
  trk::Measurement m;
  m.z << d.range, d.azimuth, d.range_rate;
  m.R = trk::Mat3::Zero();
  m.R(0, 0) = d.var_range;
  m.R(1, 1) = d.var_azimuth;
  m.R(2, 2) = d.var_range_rate;
  m.time = d.time;
  m.snr_db = d.snr_db;
  return m;
}

bool inCoverage(const RadarParams& p, const Eigen::Vector4d& s) {
  const double r = rangeOf(s);
  return r > 500.0 && r < p.max_instrumented_range() - 200.0 &&
         std::abs(rad2deg(azimuthOf(s))) < p.sector_half_deg() - 1.0;
}

struct RunResult {
  std::map<std::string, trk::TrackEvaluator> eval;
  std::map<std::string, double> step_time_us;
  double pd_sum = 0;  // tespit edilen gercek / kapsamdaki gercek
  long pd_n = 0, false_dets = 0;
  int frames = 0;
  double sp_time_per_frame = 0;
};

std::vector<trk::TrackerConfig> trackerConfigs(const RadarParams& p) {
  const double V = p.max_instrumented_range() * deg2rad(2 * p.sector_half_deg()) * 2 * p.max_unambiguous_velocity();
  std::vector<trk::TrackerConfig> cfgs;
  for (auto assoc : {trk::Association::GNN, trk::Association::JPDA})
    for (bool imm : {false, true}) {
      trk::TrackerConfig c;
      c.assoc = assoc;
      c.use_imm = imm;
      c.clutter_density = 3.0 / V;
      c.max_range = p.max_instrumented_range() + 300;
      c.max_abs_azimuth = deg2rad(p.sector_half_deg() + 3.0);
      c.blind_speed = 1.5 * p.velocity_bin();  // CFAR centigi +-1 hucre
      cfgs.push_back(c);
    }
  return cfgs;
}

RunResult runOnce(const Args& a, unsigned seed, bool write_outputs) {
  RadarParams p;
  p.mti = a.mti;
  const Scenario sc = Scenario::airDefenseDefault();
  EchoSimulator sim(p, ClutterModel::groundAndRain(), seed);
  SignalProcessor sp(p);
  CfarConfig cc;
  cc.pfa = a.pfa;
  cc.type = a.cfar == "os" ? CfarType::OS : a.cfar == "go" ? CfarType::GO : CfarType::CA;
  if (write_outputs) printBudget(p, sp);

  const fs::path out = a.out;
  std::ofstream fdet, ftruth;
  if (write_outputs) {
    fs::create_directories(out);
    fdet.open(out / "detections.csv");
    fdet << "frame,t,beam,range,azimuth,range_rate,snr_db,rbin,dbin,sigma_r,sigma_az,sigma_rr\n";
    ftruth.open(out / "truth.csv");
    ftruth << "frame,t,id,x,vx,y,vy,range,azimuth,range_rate,in_coverage,snr_single_pulse_db\n";
  }

  RunResult res;
  res.frames = a.frames;
  std::vector<std::vector<trk::Measurement>> scans(a.frames);
  std::vector<double> times(a.frames);
  double sp_total = 0.0;
  // Tespit hata istatistikleri (olcum varyans kalibrasyonu)
  double nerr_r = 0, nerr_az = 0, nerr_rr = 0;
  long nerr = 0;

  for (int f = 0; f < a.frames; ++f) {
    const double t = f * p.frame_period;
    times[f] = t;
    auto cubes = sim.simulateCPI(sc, t);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<Detection> all;
    const int nb = static_cast<int>(cubes.size());
    std::vector<RDMap> rds(nb);
    std::vector<CfarResult> cfs(nb);
    std::vector<std::vector<Detection>> beam_dets(nb);
    // Huzmeler bagimsiz: dis dongu paralel (ic OpenMP bolgeleri seri calisir)
#pragma omp parallel for schedule(dynamic, 1)
    for (int b = 0; b < nb; ++b) {
      rds[b] = sp.process(cubes[b]);
      cfs[b] = runCfar(rds[b].power, cc);
      beam_dets[b] = extractDetections(rds[b], cfs[b], sp, cubes[b].beam, cubes[b].az_center, t);
    }
    for (const auto& d : beam_dets) all.insert(all.end(), d.begin(), d.end());
    auto merged = mergeBeamDetections(all, p);
    sp_total += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    // Gercek hedeflerle eslestir: Pd ve olcum hatasi
    std::vector<char> det_true(merged.size(), 0);
    for (const auto& tg : sc.targets) {
      if (!tg.alive(t)) continue;
      const auto s = tg.stateAt(t + 0.5 * p.cpi_time());
      const bool cov = inCoverage(p, s);
      if (write_outputs)
        ftruth << f << ',' << t << ',' << tg.id << ',' << s(0) << ',' << s(1) << ',' << s(2) << ',' << s(3) << ','
               << rangeOf(s) << ',' << azimuthOf(s) << ',' << rangeRateOf(s) << ',' << cov << ','
               << lin2db(singlePulseSNR(p, rangeOf(s), tg.rcs)) << '\n';
      if (!cov) continue;
      res.pd_n++;
      int best = -1;
      double bestd = 1e9;
      for (std::size_t k = 0; k < merged.size(); ++k) {
        const auto& d = merged[k];
        const double dr = d.range - rangeOf(s), dv = d.range_rate - rangeRateOf(s);
        const double daz = wrapAngle(d.azimuth - azimuthOf(s));
        if (std::abs(dr) < 60 && std::abs(dv) < 8 && std::abs(daz) < deg2rad(3)) {
          const double dist = std::abs(dr) / 15.0 + std::abs(dv) / 4.0;
          if (dist < bestd) { bestd = dist; best = static_cast<int>(k); }
        }
      }
      if (best >= 0) {
        res.pd_sum += 1;
        det_true[best] = 1;
        const auto& d = merged[best];
        nerr_r += std::pow(d.range - rangeOf(s), 2) / d.var_range;
        nerr_az += std::pow(wrapAngle(d.azimuth - azimuthOf(s)), 2) / d.var_azimuth;
        nerr_rr += std::pow(d.range_rate - rangeRateOf(s), 2) / d.var_range_rate;
        ++nerr;
      }
    }
    for (char c : det_true) if (!c) res.false_dets++;

    for (const auto& d : merged) {
      scans[f].push_back(toMeas(d));
      if (write_outputs)
        fdet << f << ',' << t << ',' << d.beam << ',' << d.range << ',' << d.azimuth << ',' << d.range_rate << ','
             << d.snr_db << ',' << d.rbin << ',' << d.dbin << ',' << std::sqrt(d.var_range) << ','
             << std::sqrt(d.var_azimuth) << ',' << std::sqrt(d.var_range_rate) << '\n';
    }

    if (write_outputs && f == a.snapshot_frame) {
      // Anlik goruntu: tum huzmelerin RD haritalari (MTI'li/MTI'siz), CFAR esikleri, ham/sikistirilmis darbe
      const fs::path sd = out / "snapshot";
      fs::create_directories(sd);
      for (std::size_t b = 0; b < rds.size(); ++b) {
        const std::string tag = std::to_string(b);
        npy::saveMatrix((sd / ("rd_mti_beam" + tag + ".npy")).string(), rds[b].power);
        npy::saveMatrix((sd / ("cfar_thr_beam" + tag + ".npy")).string(), cfs[b].threshold);
        const RDMap raw = sp.processNoMTI(cubes[b]);
        npy::saveMatrix((sd / ("rd_nomti_beam" + tag + ".npy")).string(), raw.power);
      }
      // Ornek huzme icin ham ve sikistirilmis darbeler
      const int b = 4;
      npy::saveMatrix((sd / "raw_beam4.npy").string(), cubes[b].sum);
      npy::saveMatrix((sd / "pc_beam4.npy").string(), sp.pulseCompress(cubes[b].sum));
      std::ofstream meta(sd / "meta.csv");
      meta << "key,value\nframe," << f << "\nt," << t << "\nrange_bin," << p.range_bin() << "\nprf," << p.prf
           << "\nlambda," << p.lambda() << "\nnum_doppler," << p.num_doppler_bins() << "\nnum_beams," << p.num_beams
           << "\nbeamwidth_deg," << p.beamwidth_deg << "\nfs," << p.fs << "\npfa," << a.pfa << "\ncfar," << a.cfar << '\n';
    }
    if (write_outputs && (f % 10 == 0 || f == a.frames - 1))
      std::printf("  tarama %3d/%d: %3zu ham tespit -> %2zu birlesik\n", f + 1, a.frames, all.size(), merged.size());
  }
  res.sp_time_per_frame = sp_total / a.frames;

  if (write_outputs && nerr > 0) {
    std::printf("\nOlcum kalibrasyonu (dogru tespitler, beklenen ~1): E[e_r^2/s_r^2]=%.2f  "
                "E[e_az^2/s_az^2]=%.2f  E[e_rr^2/s_rr^2]=%.2f  (n=%ld)\n",
                nerr_r / nerr, nerr_az / nerr, nerr_rr / nerr, nerr);
    std::printf("Sinyal isleme (gercek kosu): tarama basina %.2f ms (%d huzme x Sigma/Delta), "
                "CPI = %.2f ms\n", res.sp_time_per_frame * 1e3, p.num_beams, p.cpi_time() * 1e3);
  }

  // ---- Takip ----
  for (const auto& cfg : trackerConfigs(p)) {
    trk::Tracker tracker(cfg);
    trk::TrackEvaluator ev;
    std::ofstream ftr;
    if (write_outputs) {
      ftr.open(out / ("tracks_" + tracker.name() + ".csv"));
      ftr << "frame,t,id,status,x,vx,y,vy,sx,sy,mu_cv,mu_ctp,mu_ctm\n";
    }
    double tsum = 0;
    for (int f = 0; f < a.frames; ++f) {
      tracker.step(times[f], scans[f]);
      tsum += tracker.lastStepSeconds();
      std::vector<trk::TruthPoint> truth;
      for (const auto& tg : sc.targets) {
        if (!tg.alive(times[f])) continue;
        const auto s = tg.stateAt(times[f]);
        if (inCoverage(p, s)) truth.push_back({tg.id, s});
      }
      std::vector<trk::TrackPoint> conf;
      for (const auto& tr : tracker.tracks()) {
        const auto x = tr.filter.x();
        const auto P = tr.filter.P();
        if (tr.status == trk::TrackStatus::Confirmed) conf.push_back({tr.id, x});
        if (write_outputs) {
          const auto& mu = tr.filter.mu();
          ftr << f << ',' << times[f] << ',' << tr.id << ',' << (tr.status == trk::TrackStatus::Confirmed ? 1 : 0)
              << ',' << x(0) << ',' << x(1) << ',' << x(2) << ',' << x(3) << ',' << std::sqrt(P(0, 0)) << ','
              << std::sqrt(P(2, 2)) << ',' << mu(0) << ',' << (mu.size() > 1 ? mu(1) : 0.0) << ','
              << (mu.size() > 2 ? mu(2) : 0.0) << '\n';
        }
      }
      ev.add(times[f], truth, conf);
    }
    res.step_time_us[tracker.name()] = tsum / a.frames * 1e6;
    res.eval.emplace(tracker.name(), ev);
  }
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = parse(argc, argv);
    std::printf("Uctan uca pulse-Doppler radar + cok hedef takibi\n\n");
    std::map<std::string, std::vector<std::array<double, 7>>> agg;
    double pd = 0, fa = 0;
    long pdn = 0;
    int frames = 0;
    for (int r = 0; r < a.mc; ++r) {
      const bool first = (r == 0);
      if (!first) std::printf("Monte Carlo kosusu %d/%d...\n", r + 1, a.mc);
      RunResult res = runOnce(a, a.seed + 1000u * r, first);
      pd += res.pd_sum; pdn += res.pd_n; fa += res.false_dets; frames += res.frames;
      for (auto& [name, ev] : res.eval) {
        agg[name].push_back({ev.meanOspa(), ev.posRmse(), ev.velRmse(), ev.coverage(), ev.falseTracksPerScan(),
                             double(ev.idSwitches()), res.step_time_us[name]});
        if (first) {
          std::ofstream fo(fs::path(a.out) / ("ospa_" + name + ".csv"));
          fo << "frame,ospa\n";
          for (std::size_t i = 0; i < ev.ospaSeries().size(); ++i) fo << i << ',' << ev.ospaSeries()[i] << '\n';
          std::ofstream ft(fs::path(a.out) / ("per_target_rmse_" + name + ".csv"));
          ft << "id,pos_rmse\n";
          for (const auto& [id, v] : ev.perTargetPosRmse()) ft << id << ',' << v << '\n';
        }
      }
    }
    std::printf("\n=== Tespit basarimi (%d MC kosusu) ===\n", a.mc);
    std::printf("Pd (kapsamdaki gercek hedefler) = %.3f, birlesik yanlis tespit / tarama = %.2f\n", pd / pdn,
                fa / frames);

    std::printf("\n=== Takip basarimi (ortalama, %d MC) ===\n", a.mc);
    std::printf("%-10s %9s %9s %9s %9s %11s %9s %10s\n", "Izleyici", "OSPA[m]", "RMSEp[m]", "RMSEv", "Kapsama",
                "YanlisIz/t", "IDdegis", "adim[us]");
    std::ofstream fs_sum(fs::path(a.out) / "tracking_summary.csv");
    fs_sum << "tracker,ospa,pos_rmse,vel_rmse,coverage,false_tracks_per_scan,id_switches,step_time_us,mc_runs\n";
    for (const auto& [name, rows] : agg) {
      std::array<double, 7> m{};
      for (const auto& row : rows)
        for (int i = 0; i < 7; ++i) m[i] += row[i] / rows.size();
      std::printf("%-10s %9.1f %9.1f %9.2f %9.3f %11.2f %9.1f %10.1f\n", name.c_str(), m[0], m[1], m[2], m[3], m[4],
                  m[5], m[6]);
      fs_sum << name;
      for (double v : m) fs_sum << ',' << v;
      fs_sum << ',' << rows.size() << '\n';
    }
    std::printf("\nCiktilar: %s\n", a.out.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "Hata: %s\n", e.what());
    return 1;
  }
  return 0;
}
