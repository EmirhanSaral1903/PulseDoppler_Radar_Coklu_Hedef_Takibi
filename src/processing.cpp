#include "radar/processing.hpp"

#include <chrono>
#include <stdexcept>

#ifdef RADAR_HAVE_OPENMP
#include <omp.h>
#endif

namespace radar {

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}
}  // namespace

SignalProcessor::SignalProcessor(const RadarParams& p)
    : p_(p),
      mf_(makeLFM(p.bandwidth, p.pulse_width, p.fs),
          nextPow2(static_cast<std::size_t>(p.num_samples + p.pulse_samples() - 1)), p.range_window),
      dop_plan_(static_cast<std::size_t>(p.num_doppler_bins())) {
  nr_ = p.num_range_bins();
  nd_ = p.num_doppler_bins();
  const int P = p.num_pulses;
  if (p.mti == "none" || p.mti == "dc") mti_out_ = P;
  else if (p.mti == "2pulse") mti_out_ = P - 1;
  else if (p.mti == "3pulse") mti_out_ = P - 2;
  else throw std::invalid_argument("Bilinmeyen MTI modu: " + p.mti);

  if (p.mti == "dc") {
    // Yavas zamanda {1, m, m^2, ...} polinom tabaninin ortonormal hali (Gram-Schmidt)
    const int q = p.mti_poly_order + 1;
    Eigen::MatrixXd B(P, q);
    for (int m = 0; m < P; ++m)
      for (int j = 0; j < q; ++j) B(m, j) = std::pow((m - (P - 1) / 2.0) / P, j);
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(B);
    Eigen::MatrixXd Q = qr.householderQ() * Eigen::MatrixXd::Identity(P, q);
    mti_Q_ = Q.cast<std::complex<float>>();
    // Izdusumden sonra beyaz gurultu gucu (P-q)/P'ye duser; 1'e geri olcekle
    mti_scale_ = static_cast<float>(std::sqrt(static_cast<double>(P) / (P - q)));
  }

  dop_win_ = makeWindow(p.doppler_window, mti_out_);
  double s2 = 0;
  for (float w : dop_win_) s2 += double(w) * w;
  for (float& w : dop_win_) w = static_cast<float>(w / std::sqrt(s2));
}

double SignalProcessor::dopplerOfBin(double dbin) const {
  return (dbin - nd_ / 2.0) * p_.prf / nd_;
}

CMatRM SignalProcessor::pulseCompress(const CMatRM& raw) const {
  const int P = static_cast<int>(raw.rows());
  const int Ns = static_cast<int>(raw.cols());
  const std::size_t nfft = mf_.nfft;
  CMatRM out(P, nr_);
#pragma omp parallel
  {
    std::vector<cf> buf(nfft);
#pragma omp for schedule(static)
    for (int m = 0; m < P; ++m) {
      std::fill(buf.begin(), buf.end(), cf(0, 0));
      std::copy(raw.row(m).data(), raw.row(m).data() + Ns, buf.begin());
      mf_.plan.forward(buf.data());
      const cf* H = mf_.freq_response.data();
      for (std::size_t i = 0; i < nfft; ++i) {
        const cf a = buf[i], h = H[i];
        buf[i] = cf(a.real() * h.real() - a.imag() * h.imag(), a.real() * h.imag() + a.imag() * h.real());
      }
      mf_.plan.inverse(buf.data());
      std::copy(buf.begin(), buf.begin() + nr_, out.row(m).data());
    }
  }
  return out;
}

CMatRM SignalProcessor::mti(const CMatRM& x) const {
  const int P = static_cast<int>(x.rows());
  if (p_.mti == "none") return x;
  if (p_.mti == "2pulse") {
    const float s = 1.0f / std::sqrt(2.0f);
    return (x.bottomRows(P - 1) - x.topRows(P - 1)) * s;
  }
  if (p_.mti == "3pulse") {
    const float s = 1.0f / std::sqrt(6.0f);
    return (x.bottomRows(P - 2) - 2.0f * x.middleRows(1, P - 2) + x.topRows(P - 2)) * s;
  }
  if (p_.mti_poly_order == 0) {
    // Hizli yol: sutun (menzil hucresi) ortalamasini cikar; satir-oncelikli bellege uygun.
    const int Nr = static_cast<int>(x.cols());
    std::vector<cf> mean(Nr, cf(0, 0));
    for (int m = 0; m < P; ++m) {
      const cf* r = x.row(m).data();
      for (int n = 0; n < Nr; ++n) mean[n] += r[n];
    }
    const float inv = 1.0f / static_cast<float>(P);
    for (auto& v : mean) v *= inv;
    CMatRM y(P, Nr);
    for (int m = 0; m < P; ++m) {
      const cf* r = x.row(m).data();
      cf* o = y.row(m).data();
      for (int n = 0; n < Nr; ++n) o[n] = (r[n] - mean[n]) * mti_scale_;
    }
    return y;
  }
  // Genel durum: y = (I - Q Q^H) x. O(P*q*Nr): once Q^H x, sonra cikar.
  const Eigen::MatrixXcf coef = mti_Q_.adjoint() * x;   // q x Nr
  CMatRM y = x;
  y.noalias() -= mti_Q_ * coef;
  y *= mti_scale_;
  return y;
}

CMatRM SignalProcessor::doppler(const CMatRM& x) const {
  const int Pp = static_cast<int>(x.rows());
  const int Nr = static_cast<int>(x.cols());
  CMatRM out(nd_, Nr);
  // Doseme (tile) bazli kose donusu: B menzil hucresi birlikte okunur/yazilir; hem okuma
  // (x satirlari) hem yazma (out satirlari) ardisik B elemanlik bloklarla yapilir.
  constexpr int B = 16;
  const int ntiles = (Nr + B - 1) / B;
#pragma omp parallel
  {
    std::vector<cf> buf(static_cast<std::size_t>(B) * nd_);
#pragma omp for schedule(static)
    for (int tile = 0; tile < ntiles; ++tile) {
      const int n0 = tile * B, nb = std::min(B, Nr - n0);
      std::fill(buf.begin(), buf.end(), cf(0, 0));
      for (int m = 0; m < Pp; ++m) {
        const cf* r = x.row(m).data() + n0;
        const float w = dop_win_[m];
        for (int j = 0; j < nb; ++j) buf[static_cast<std::size_t>(j) * nd_ + m] = r[j] * w;
      }
      for (int j = 0; j < nb; ++j) {
        cf* b = buf.data() + static_cast<std::size_t>(j) * nd_;
        dop_plan_.forward(b);
        fftshift(b, nd_);
      }
      for (int k = 0; k < nd_; ++k) {
        cf* o = out.row(k).data() + n0;
        for (int j = 0; j < nb; ++j) o[j] = buf[static_cast<std::size_t>(j) * nd_ + k];
      }
    }
  }
  return out;
}

FMatRM SignalProcessor::power(const CMatRM& x) {
  return x.cwiseAbs2();
}

RDMap SignalProcessor::process(const BeamCube& cube, StageTimes* t) const {
  RDMap rd;
  auto t0 = Clock::now();
  CMatRM pcs = pulseCompress(cube.sum);
  CMatRM pcd = pulseCompress(cube.diff);
  if (t) t->pulse_compression += since(t0);
  t0 = Clock::now();
  CMatRM ms = mti(pcs);
  CMatRM md = mti(pcd);
  if (t) t->mti += since(t0);
  t0 = Clock::now();
  rd.sum = doppler(ms);
  rd.diff = doppler(md);
  if (t) t->doppler += since(t0);
  t0 = Clock::now();
  rd.power = power(rd.sum);
  if (t) { t->power += since(t0); t->calls++; }
  return rd;
}

RDMap SignalProcessor::processNoMTI(const BeamCube& cube) const {
  RadarParams q = p_;
  q.mti = "none";
  SignalProcessor sp(q);
  return sp.process(cube);
}

std::vector<double> SignalProcessor::mtiVelocityResponseDb(const std::vector<double>& vels) const {
  // Birim genlikli hareketli hedef -> MTI -> pencereli Doppler -> en buyuk Doppler cikisi.
  // Gurultu 1'e normalize edildiginden sonuc "SNR kazanci" (dB) cinsindendir.
  std::vector<double> out;
  const int P = p_.num_pulses;
  for (double v : vels) {
    const double fd = -2.0 * v / p_.lambda();
    CMatRM x(P, 1);
    for (int m = 0; m < P; ++m) {
      const double ph = 2.0 * kPi * fd * m / p_.prf;
      x(m, 0) = cf(static_cast<float>(std::cos(ph)), static_cast<float>(std::sin(ph)));
    }
    CMatRM d = doppler(mti(x));
    out.push_back(lin2db(std::max(1e-20, double(d.cwiseAbs2().maxCoeff()))));
  }
  return out;
}

}  // namespace radar
