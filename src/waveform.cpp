#include "radar/waveform.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace radar {

std::vector<cf> makeLFM(double bandwidth, double pulse_width, double fs) {
  const int n = static_cast<int>(std::lround(pulse_width * fs));
  const double k = bandwidth / pulse_width;
  std::vector<cf> s(n);
  for (int i = 0; i < n; ++i) {
    const double t = i / fs - pulse_width / 2.0;
    const double ph = kPi * k * t * t;
    s[i] = cf(static_cast<float>(std::cos(ph)), static_cast<float>(std::sin(ph)));
  }
  return s;
}

std::vector<float> taylorWindow(int n, int nbar, double sll_db) {
  const double eta = std::pow(10.0, sll_db / 20.0);
  const double A = std::acosh(eta) / kPi;
  const double sigma2 = nbar * nbar / (A * A + (nbar - 0.5) * (nbar - 0.5));
  std::vector<double> F(nbar, 0.0);
  for (int m = 1; m < nbar; ++m) {
    double num = 1.0, den = 1.0;
    for (int i = 1; i < nbar; ++i) {
      num *= 1.0 - (m * m / sigma2) / (A * A + (i - 0.5) * (i - 0.5));
      if (i != m) den *= 1.0 - static_cast<double>(m * m) / (i * i);
    }
    F[m] = ((m % 2 == 1) ? 1.0 : -1.0) * num / (2.0 * den);
  }
  std::vector<float> w(n);
  double wmax = 0.0;
  std::vector<double> tmp(n);
  for (int k = 0; k < n; ++k) {
    double v = 1.0;
    const double x = (k - n / 2.0 + 0.5) / n;
    for (int m = 1; m < nbar; ++m) v += 2.0 * F[m] * std::cos(2.0 * kPi * m * x);
    tmp[k] = v;
    wmax = std::max(wmax, v);
  }
  for (int k = 0; k < n; ++k) w[k] = static_cast<float>(tmp[k] / wmax);
  return w;
}

std::vector<float> makeWindow(const std::string& name, int n) {
  std::vector<float> w(n, 1.0f);
  if (n <= 1 || name == "rect" || name == "none") return w;
  if (name == "taylor") return taylorWindow(n);
  for (int i = 0; i < n; ++i) {
    const double x = 2.0 * kPi * i / (n - 1);
    double v = 1.0;
    if (name == "hann") v = 0.5 - 0.5 * std::cos(x);
    else if (name == "hamming") v = 0.54 - 0.46 * std::cos(x);
    else if (name == "blackman") v = 0.42 - 0.5 * std::cos(x) + 0.08 * std::cos(2 * x);
    else throw std::invalid_argument("Bilinmeyen pencere: " + name);
    w[i] = static_cast<float>(v);
  }
  return w;
}

double windowSnrLossDb(const std::vector<float>& w) {
  double s = 0, s2 = 0;
  for (float v : w) { s += v; s2 += double(v) * v; }
  return lin2db(s * s / (w.size() * s2));
}

MatchedFilter::MatchedFilter(const std::vector<cf>& pulse, std::size_t n, const std::string& window)
    : nfft(n), plan(n) {
  if (pulse.size() > n) throw std::invalid_argument("MatchedFilter: nfft darbe boyundan kucuk");
  const auto w = makeWindow(window, static_cast<int>(pulse.size()));
  reference.resize(pulse.size());
  double energy = 0.0;
  for (std::size_t i = 0; i < pulse.size(); ++i) {
    reference[i] = pulse[i] * w[i];
    energy += std::norm(reference[i]);
  }
  const float scale = static_cast<float>(1.0 / std::sqrt(energy));
  freq_response.assign(n, cf(0, 0));
  for (std::size_t i = 0; i < pulse.size(); ++i) freq_response[i] = reference[i] * scale;
  plan.forward(freq_response.data());
  for (auto& v : freq_response) v = std::conj(v);
  // Tepe kazanci: |sum(w |s|^2)|^2 / ||w s||^2  (giris gurultu varyansi 1 kabul)
  double coh = 0.0;
  for (std::size_t i = 0; i < pulse.size(); ++i) coh += w[i] * std::norm(pulse[i]);
  peak_gain_db = lin2db(coh * coh / energy);
}

}  // namespace radar
