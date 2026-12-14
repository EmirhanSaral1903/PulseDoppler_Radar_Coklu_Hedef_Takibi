#pragma once
// LFM (chirp) darbe uretimi, pencere fonksiyonlari ve uyumlu filtre referansi.
#include "radar/common.hpp"
#include "radar/fft.hpp"
#include "radar/params.hpp"

#include <string>

namespace radar {

// Taban bant LFM: s(t) = exp(j*pi*k*(t - Tp/2)^2), k = B/Tp, 0 <= t < Tp
std::vector<cf> makeLFM(double bandwidth, double pulse_width, double fs);

// Pencereler: "rect", "hann", "hamming", "blackman", "taylor" (nbar=4, -35 dB)
std::vector<float> makeWindow(const std::string& name, int n);
std::vector<float> taylorWindow(int n, int nbar = 4, double sll_db = 35.0);

// Pencere kayiplari
double windowSnrLossDb(const std::vector<float>& w);  // isleme kazanci kaybi (<=0 dB)

// Frekans bolgesinde uyumlu filtre: H(f) = conj(FFT{w*s}) / ||w*s||.
// ||h|| = 1 normalize edildigi icin cikis gurultu gucu giris gurultu gucune esittir,
// boylece cikistaki tepe SNR'i dogrudan "sikistirma kazanci"ni gosterir.
struct MatchedFilter {
  std::size_t nfft = 0;
  std::vector<cf> reference;      // zaman bolgesi referans (pencereli)
  std::vector<cf> freq_response;  // H(f), boyu nfft
  FFTPlan plan;
  double peak_gain_db = 0.0;      // tek hedef icin SNR kazanci (teori: TB - pencere kaybi)

  MatchedFilter() = default;
  MatchedFilter(const std::vector<cf>& pulse, std::size_t nfft, const std::string& window);
};

}  // namespace radar
