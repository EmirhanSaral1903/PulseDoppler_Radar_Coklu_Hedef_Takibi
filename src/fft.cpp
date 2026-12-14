#include "radar/fft.hpp"

#include <algorithm>
#include <stdexcept>

namespace radar {

FFTPlan::FFTPlan(std::size_t n) : n_(n) {
  if (n == 0) return;
  if (!isPow2(n)) throw std::invalid_argument("FFTPlan: N 2'nin kuvveti olmali");
  std::size_t logn = 0;
  while ((std::size_t{1} << logn) < n) ++logn;
  bitrev_.resize(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t r = 0;
    for (std::size_t b = 0; b < logn; ++b)
      if (i & (std::size_t{1} << b)) r |= std::size_t{1} << (logn - 1 - b);
    bitrev_[i] = r;
  }
  // Asama basina bitisik twiddle dizileri (ileri ve ters): len = 2, 4, ..., N icin
  // k < len/2 -> exp(-+j 2 pi k / len). Ic dongu bellekte ardisik okur ve vektorlesir.
  twiddle_.clear();
  twiddle_inv_.clear();
  for (std::size_t len = 2; len <= n; len <<= 1)
    for (std::size_t k = 0; k < len / 2; ++k) {
      const double a = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(len);
      twiddle_.emplace_back(static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a)));
      twiddle_inv_.emplace_back(static_cast<float>(std::cos(a)), static_cast<float>(-std::sin(a)));
    }
}

void FFTPlan::transform(cf* xc, bool inv) const {
  const std::size_t n = n_;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t j = bitrev_[i];
    if (j > i) std::swap(xc[i], xc[j]);
  }
  float* __restrict x = reinterpret_cast<float*>(xc);  // [re0, im0, re1, im1, ...]
  // Ilk asama (len = 2): twiddle = 1
  for (std::size_t i = 0; i < n; i += 2) {
    const float ar = x[2 * i], ai = x[2 * i + 1], br = x[2 * i + 2], bi = x[2 * i + 3];
    x[2 * i] = ar + br; x[2 * i + 1] = ai + bi;
    x[2 * i + 2] = ar - br; x[2 * i + 3] = ai - bi;
  }
  const cf* tw_all = inv ? twiddle_inv_.data() : twiddle_.data();
  std::size_t off = 1;  // len=2 asamasinin twiddle'i atlandi
  for (std::size_t len = 4; len <= n; len <<= 1) {
    const std::size_t half = len / 2;
    const float* __restrict tw = reinterpret_cast<const float*>(tw_all + off);
    off += half;
    for (std::size_t i = 0; i < n; i += len) {
      float* __restrict a = x + 2 * i;
      float* __restrict b = x + 2 * (i + half);
      for (std::size_t k = 0; k < half; ++k) {
        const float wr = tw[2 * k], wi = tw[2 * k + 1];
        const float br = b[2 * k], bi = b[2 * k + 1];
        const float tr = wr * br - wi * bi, ti = wr * bi + wi * br;
        const float ar = a[2 * k], ai = a[2 * k + 1];
        a[2 * k] = ar + tr; a[2 * k + 1] = ai + ti;
        b[2 * k] = ar - tr; b[2 * k + 1] = ai - ti;
      }
    }
  }
  if (inv) {
    const float sc = 1.0f / static_cast<float>(n);
    for (std::size_t i = 0; i < 2 * n; ++i) x[i] *= sc;
  }
}

void FFTPlan::forward(cf* data) const { transform(data, false); }
void FFTPlan::inverse(cf* data) const { transform(data, true); }

std::vector<cf> dftNaive(const std::vector<cf>& x, bool inverse) {
  const std::size_t n = x.size();
  std::vector<cf> y(n);
  const double sgn = inverse ? 1.0 : -1.0;
  for (std::size_t k = 0; k < n; ++k) {
    cd acc(0, 0);
    for (std::size_t m = 0; m < n; ++m) {
      const double a = sgn * 2.0 * kPi * static_cast<double>(k * m % n) / static_cast<double>(n);
      acc += cd(x[m]) * cd(std::cos(a), std::sin(a));
    }
    if (inverse) acc /= static_cast<double>(n);
    y[k] = cf(acc);
  }
  return y;
}

void fftshift(cf* d, std::size_t n) { std::rotate(d, d + n / 2, d + n); }
void fftshift(float* d, std::size_t n) { std::rotate(d, d + n / 2, d + n); }

}  // namespace radar
