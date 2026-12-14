#pragma once
// Radar parametreleri ve bunlardan turetilen buyuklukler.
// Varsayilanlar: S-bant, kisa menzilli hava savunma (SHORAD) arama radari,
// elektronik taramali dizi, 12 huzmelik +-30 derece sektor.
#include "radar/common.hpp"

#include <string>

namespace radar {

struct RadarParams {
  // Dalga sekli
  double fc = 3.0e9;        // tasiyici frekans [Hz]
  double bandwidth = 8.0e6; // LFM bant genisligi [Hz]
  double pulse_width = 20e-6;  // darbe suresi [s]
  double fs = 10.0e6;       // kompleks ornekleme hizi [Hz]
  double prf = 10.0e3;      // darbe tekrarlama frekansi [Hz]
  int num_pulses = 64;      // CPI basina darbe
  int num_samples = 1000;   // PRI basina alinan hizli-zaman ornegi

  // Verici / anten / alici (radar denklemi)
  double peak_power = 200.0;   // tepe guc [W]
  double gain_db = 30.0;       // anten kazanci (tek yon) [dB]
  double noise_figure_db = 3.0;
  double losses_db = 8.0;      // sistem kayiplari [dB]

  // Huzme ve tarama
  double beamwidth_deg = 5.0;  // 3 dB huzme genisligi
  int num_beams = 12;          // sektor = num_beams * beamwidth
  double monopulse_slope = 1.6;  // fark/toplam egimi (normalize, theta/theta3 basina)
  double frame_period = 1.0;   // sektor yenileme suresi [s]

  // Isleme
  std::string range_window = "taylor";    // darbe sikistirma penceresi
  std::string doppler_window = "hamming"; // Doppler penceresi
  // MTI: "none", "2pulse", "3pulse" (binom iptal ediciler) veya "dc"
  // (yavas zamanda dusuk dereceli polinom alt uzayina dik izdusum; yuksek PRF'de
  // dar centik verir). Bkz. README "MTI secimi".
  std::string mti = "dc";
  int mti_poly_order = 0;      // "dc" icin: 0 = ortalama cikarma, 1 = +dogrusal terim

  // ---- Turetilmis buyuklukler ----
  double lambda() const { return kC / fc; }
  double pri() const { return 1.0 / prf; }
  double cpi_time() const { return num_pulses * pri(); }
  int pulse_samples() const { return static_cast<int>(std::lround(pulse_width * fs)); }
  double range_bin() const { return kC / (2.0 * fs); }
  double range_resolution() const { return kC / (2.0 * bandwidth); }
  double max_unambiguous_range() const { return kC / (2.0 * prf); }
  double max_unambiguous_velocity() const { return lambda() * prf / 4.0; }
  // Darbe sikistirmadan sonra gecerli (tam ortusmeli) menzil hucresi sayisi
  int num_range_bins() const { return num_samples - pulse_samples() + 1; }
  double max_instrumented_range() const { return num_range_bins() * range_bin(); }
  int num_doppler_bins() const { return static_cast<int>(nextPow2(static_cast<std::size_t>(num_pulses))); }
  double velocity_bin() const { return lambda() * prf / (2.0 * num_doppler_bins()); }
  double time_bandwidth() const { return bandwidth * pulse_width; }
  double beam_center_deg(int b) const {
    return (b - (num_beams - 1) / 2.0) * beamwidth_deg;
  }
  double sector_half_deg() const { return num_beams * beamwidth_deg / 2.0; }
};

}  // namespace radar
