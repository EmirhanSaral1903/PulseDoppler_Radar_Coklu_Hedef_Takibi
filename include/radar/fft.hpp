#pragma once
// Iteratif radix-2 FFT (Cooley-Tukey, DIT). Twiddle ve bit-ters indeksleri
// plan olusturulurken bir kez hesaplanir; plan thread-safe ve tekrar kullanilabilir.
#include "radar/common.hpp"

namespace radar {

class FFTPlan {
 public:
  explicit FFTPlan(std::size_t n = 0);
  std::size_t size() const { return n_; }
  // Yerinde ileri (isaret -1) / ters (isaret +1, 1/N olceklemeli) donusum.
  void forward(cf* data) const;
  void inverse(cf* data) const;

 private:
  void transform(cf* data, bool inverse) const;
  std::size_t n_ = 0;
  std::vector<std::size_t> bitrev_;
  std::vector<cf> twiddle_, twiddle_inv_;  // asama basina bitisik twiddle'lar
};

// Basit yardimcilar (referans ve testler icin)
std::vector<cf> dftNaive(const std::vector<cf>& x, bool inverse = false);
void fftshift(cf* data, std::size_t n);
void fftshift(float* data, std::size_t n);

}  // namespace radar
