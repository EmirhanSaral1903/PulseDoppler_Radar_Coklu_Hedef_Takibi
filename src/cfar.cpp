#include "radar/cfar.hpp"

#include <algorithm>
#include <limits>

namespace radar {

double caAlpha(int n, double pfa) { return n * (std::pow(pfa, -1.0 / n) - 1.0); }

double osPfa(int n, int k, double alpha) {
  // Pfa = prod_{i=0}^{k-1} (n - i) / (n - i + alpha)   (Rohling, 1983)
  double p = 1.0;
  for (int i = 0; i < k; ++i) p *= (n - i) / (n - i + alpha);
  return p;
}

double osAlpha(int n, int k, double pfa) {
  double lo = 0.0, hi = 1.0;
  while (osPfa(n, k, hi) > pfa) hi *= 2.0;
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    (osPfa(n, k, mid) > pfa ? lo : hi) = mid;
  }
  return 0.5 * (lo + hi);
}

CfarResult runCfar(const FMatRM& pw, const CfarConfig& c) {
  const int Nd = static_cast<int>(pw.rows()), Nr = static_cast<int>(pw.cols());
  CfarResult res;
  res.threshold = FMatRM::Constant(Nd, Nr, std::numeric_limits<float>::infinity());
  res.mask.setZero(Nd, Nr);
  const int gr = c.guard_range, tr = c.train_range;

  if (c.type == CfarType::OS) {
    // Yalnizca menzil boyunca OS-CFAR (k. sira istatistigi)
    const int n = 2 * tr;
    const int k = std::max(1, std::min(n, static_cast<int>(std::lround(c.os_k_fraction * n))));
    const float alpha = static_cast<float>(osAlpha(n, k, c.pfa));
#pragma omp parallel
    {
      std::vector<float> buf(n);
#pragma omp for schedule(static)
      for (int d = 0; d < Nd; ++d) {
        for (int r = gr + tr; r < Nr - gr - tr; ++r) {
          int j = 0;
          for (int i = r - gr - tr; i < r - gr; ++i) buf[j++] = pw(d, i);
          for (int i = r + gr + 1; i <= r + gr + tr; ++i) buf[j++] = pw(d, i);
          std::nth_element(buf.begin(), buf.begin() + (k - 1), buf.end());
          res.threshold(d, r) = alpha * buf[k - 1];
        }
      }
    }
  } else {
    // 2B CA/GO-CFAR: Doppler ekseni dairesel; toplamlar integral goruntu ile O(1)/hucre.
    const int gd = c.guard_doppler, td = c.train_doppler;
    const int pad = gd + td;
    const int H = Nd + 2 * pad;
    // S(i, j) = sum_{a<i, b<j} padded(a, b)
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> S =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>::Zero(H + 1, Nr + 1);
    for (int i = 0; i < H; ++i) {
      const int d = ((i - pad) % Nd + Nd) % Nd;
      double rowacc = 0.0;
      for (int j = 0; j < Nr; ++j) {
        rowacc += pw(d, j);
        S(i + 1, j + 1) = S(i, j + 1) + rowacc;
      }
    }
    auto box = [&](int i0, int j0, int i1, int j1) {  // [i0, i1) x [j0, j1)
      return S(i1, j1) - S(i0, j1) - S(i1, j0) + S(i0, j0);
    };
    const int outer_area = (2 * pad + 1) * (2 * (gr + tr) + 1);
    const int inner_area = (2 * gd + 1) * (2 * gr + 1);
    const int n_train = outer_area - inner_area;
    const float alpha_ca = static_cast<float>(caAlpha(n_train, c.pfa));
    // GO-CFAR: iki menzil yarisi (her biri tr x (2*pad+1)) icin; esik carpani yaklasik
    // olarak yarim pencere CA carpaniyla alinir (kucuk Pfa'da muhafazakar).
    const int n_half = tr * (2 * pad + 1);
    const float alpha_go = static_cast<float>(caAlpha(n_half, c.pfa / 2.0));
#pragma omp parallel for schedule(static)
    for (int d = 0; d < Nd; ++d) {
      const int i = d + pad;  // padded satir
      for (int r = gr + tr; r < Nr - gr - tr; ++r) {
        float thr;
        if (c.type == CfarType::CA) {
          const double outer = box(i - pad, r - gr - tr, i + pad + 1, r + gr + tr + 1);
          const double inner = box(i - gd, r - gr, i + gd + 1, r + gr + 1);
          thr = alpha_ca * static_cast<float>((outer - inner) / n_train);
        } else {
          // GO: sol ve sag egitim bloklari (Doppler'de tum pencere, menzilde yalniz egitim)
          const double left = box(i - pad, r - gr - tr, i + pad + 1, r - gr);
          const double right = box(i - pad, r + gr + 1, i + pad + 1, r + gr + tr + 1);
          thr = alpha_go * static_cast<float>(std::max(left, right) / n_half);
        }
        res.threshold(d, r) = thr;
      }
    }
  }
  if (c.notch_bins >= 0)
    for (int d = Nd / 2 - c.notch_bins; d <= Nd / 2 + c.notch_bins; ++d)
      if (d >= 0 && d < Nd) res.threshold.row(d).setConstant(std::numeric_limits<float>::infinity());
  int count = 0;
  for (int d = 0; d < Nd; ++d)
    for (int r = 0; r < Nr; ++r)
      if (pw(d, r) > res.threshold(d, r)) { res.mask(d, r) = 1; ++count; }
  res.num_detections = count;
  return res;
}

namespace {
// Log-parabol (Gauss) tepe interpolasyonu, sonuc [-0.5, 0.5]
double interpPeak(double pm, double p0, double pp) {
  pm = std::log(std::max(pm, 1e-12)); p0 = std::log(std::max(p0, 1e-12)); pp = std::log(std::max(pp, 1e-12));
  const double den = pm - 2.0 * p0 + pp;
  if (den >= 0.0) return 0.0;
  return std::clamp(0.5 * (pm - pp) / den, -0.5, 0.5);
}
}  // namespace

std::vector<Detection> extractDetections(const RDMap& rd, const CfarResult& cfar,
                                         const SignalProcessor& sp, int beam, double beam_az,
                                         double time) {
  const auto& P = sp.params();
  const auto& pw = rd.power;
  const int Nd = static_cast<int>(pw.rows()), Nr = static_cast<int>(pw.cols());
  std::vector<Detection> out;
  for (int d = 0; d < Nd; ++d) {
    for (int r = 1; r < Nr - 1; ++r) {
      if (!cfar.mask(d, r)) continue;
      const float p0 = pw(d, r);
      bool is_max = true;
      for (int dd = -1; dd <= 1 && is_max; ++dd)
        for (int dr = -1; dr <= 1; ++dr) {
          if (!dd && !dr) continue;
          const int d2 = (d + dd + Nd) % Nd;
          if (pw(d2, r + dr) > p0) { is_max = false; break; }
        }
      if (!is_max) continue;
      Detection det;
      det.beam = beam;
      det.rbin = r;
      det.dbin = d;
      det.time = time;
      const double dr = interpPeak(pw(d, r - 1), p0, pw(d, r + 1));
      const double dd = interpPeak(pw((d - 1 + Nd) % Nd, r), p0, pw((d + 1) % Nd, r));
      det.range = sp.rangeOfBin(r + dr);
      det.range_rate = sp.rangeRateOfBin(d + dd);
      const cf s = rd.sum(d, r), df = rd.diff(d, r);
      const double ratio = (double(df.real()) * s.real() + double(df.imag()) * s.imag()) / std::norm(s);
      const double th3 = deg2rad(P.beamwidth_deg);
      det.azimuth = beam_az + th3 * ratio / P.monopulse_slope;
      const double snr = std::max(1.0, double(p0));
      det.snr_db = lin2db(snr);
      // CRLB benzeri olcum belirsizlikleri (+ kucuk taban)
      const double k = 1.0 / std::sqrt(2.0 * snr);
      const double sr = std::max(0.5, 1.2 * P.range_resolution() * k);
      const double sv = std::max(0.2, 1.3 * P.velocity_bin() * k);
      const double sa = std::max(deg2rad(0.05), th3 / P.monopulse_slope * k);
      det.var_range = sr * sr;
      det.var_range_rate = sv * sv;
      det.var_azimuth = sa * sa;
      out.push_back(det);
    }
  }
  // Menzil/Doppler yan lob bastirma: ayni huzmede yakinda 25 dB'den daha guclu tepe varsa at
  std::vector<Detection> kept;
  for (const auto& a : out) {
    bool sidelobe = false;
    for (const auto& b : out) {
      if (&a == &b) continue;
      const int ddop = std::min(std::abs(a.dbin - b.dbin), Nd - std::abs(a.dbin - b.dbin));
      const bool near_r = std::abs(a.rbin - b.rbin) <= 10 && ddop <= 1;
      const bool near_d = std::abs(a.rbin - b.rbin) <= 1 && ddop <= 6;
      if ((near_r || near_d) && b.snr_db - a.snr_db > 25.0) { sidelobe = true; break; }
    }
    if (!sidelobe) kept.push_back(a);
  }
  return kept;
}

std::vector<Detection> mergeBeamDetections(std::vector<Detection> dets, const RadarParams& p) {
  std::sort(dets.begin(), dets.end(), [](const Detection& a, const Detection& b) { return a.snr_db > b.snr_db; });
  std::vector<Detection> out;
  const double th3 = deg2rad(p.beamwidth_deg);
  for (const auto& d : dets) {
    bool dup = false;
    for (const auto& o : out) {
      if (std::abs(d.range - o.range) < 2.0 * p.range_resolution() &&
          std::abs(d.range_rate - o.range_rate) < 2.0 * p.velocity_bin() &&
          std::abs(d.azimuth - o.azimuth) < 1.5 * th3 && d.beam != o.beam) {
        dup = true;
        break;
      }
    }
    if (!dup) out.push_back(d);
  }
  return out;
}

}  // namespace radar
