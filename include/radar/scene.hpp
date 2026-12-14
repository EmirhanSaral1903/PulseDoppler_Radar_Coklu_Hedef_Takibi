#pragma once
// Hedef kinematigi, radar denklemi, kargasa (clutter) modeli ve ham eko simulatoru.
//
// Geometri: radar orijinde, x = dogu, y = kuzey (sektor merkezi). Azimut kuzeyden
// saat yonunde olculur: az = atan2(x, y). Durum vektoru [x, vx, y, vy].
#include "radar/common.hpp"
#include "radar/fft.hpp"
#include "radar/params.hpp"

#include <random>
#include <string>

namespace radar {

// Belirli bir zaman araliginda sabit donus hizi (koordineli donus).
struct Maneuver {
  double t_start, t_end;
  double omega;  // [rad/s], pozitif = saat yonunun tersi (x-y duzleminde)
};

struct Target {
  int id = 0;
  std::string name;
  Eigen::Vector4d x0;  // t_birth anindaki durum [x, vx, y, vy]
  double rcs = 1.0;    // ortalama RKA [m^2] (Swerling 1: taramadan taramaya dalgalanir)
  double t_birth = 0.0, t_death = 1e9;
  std::vector<Maneuver> maneuvers;

  bool alive(double t) const { return t >= t_birth && t <= t_death; }
  // Analitik CV/CT yayilimi ile t anindaki durum.
  Eigen::Vector4d stateAt(double t) const;
};

// Tek bir adimda sabit donus hiziyla yayilim (omega ~ 0 ise CV).
Eigen::Vector4d propagateCT(const Eigen::Vector4d& x, double omega, double dt);

struct Scenario {
  std::vector<Target> targets;
  static Scenario airDefenseDefault();
};

// Kutupsal yardimcilar
inline double rangeOf(const Eigen::Vector4d& s) { return std::hypot(s(0), s(2)); }
inline double azimuthOf(const Eigen::Vector4d& s) { return std::atan2(s(0), s(2)); }
inline double rangeRateOf(const Eigen::Vector4d& s) {
  return (s(0) * s(1) + s(2) * s(3)) / rangeOf(s);
}

// Radar denklemi: tek darbe SNR (gurultu bant genisligi = fs)
double singlePulseSNR(const RadarParams& p, double range, double rcs);

// Kargasa bolgesi: belirli menzil/azimut araliginda, Gauss benzeri Doppler yayilimli
// dagitik yansitici. Yavas zaman: Gauss dagilimli Doppler'li K sinuzoid toplami.
struct ClutterPatch {
  std::string name;
  double r_min, r_max;          // [m]
  double az_min, az_max;        // [rad]
  double cnr_db_at_1km;         // ornek basina giris CNR'si (1 km'de)
  double range_exponent;        // CNR ~ R^-exponent (yuzey: 3, hacim/yagmur: 2 -> 0 ile sabit)
  double mean_velocity;         // ortalama radyal hiz [m/s]
  double sigma_velocity;        // spektral yayilim [m/s]
  double diff_channel_db = -10; // fark kanalindaki goreli guc
};

struct ClutterModel {
  std::vector<ClutterPatch> patches;
  double icm_floor_db = -65.0;  // osilator faz gurultusu / sistem kararsizligi tabani (goreli)
  static ClutterModel groundAndRain();
};

// Bir CPI'da bir huzme icin toplam (Sigma) ve fark (Delta) kanallari.
struct BeamCube {
  int beam = 0;
  double az_center = 0.0;  // [rad]
  CMatRM sum;   // num_pulses x num_samples
  CMatRM diff;
};

// Ham (sikistirilmamis) eko simulatoru. Esanli alici huzmeleri (dijital huzme
// olusturma) varsayilir: bir CPI icinde tum huzmeler ayni zamanda alinir.
class EchoSimulator {
 public:
  EchoSimulator(const RadarParams& p, const ClutterModel& clutter, unsigned seed);
  // t: CPI baslangic zamani. Hedef genlikleri her cagrida Swerling-1 ile cekilir.
  std::vector<BeamCube> simulateCPI(const Scenario& sc, double t);
  // Tek huzme (benchmark ve testler icin)
  BeamCube simulateBeam(const Scenario& sc, double t, int beam, bool with_clutter = true);
  const std::vector<cf>& pulse() const { return pulse_; }
  // Huzme deseni (tek yon gerilim) ve monopuls oranlari
  double beamVoltage(double off_axis) const;

 private:
  std::vector<cd> drawAmplitudes(const Scenario& sc, double t);  // Swerling-1 karmasik genlik
  BeamCube simulateBeamAmps(const Scenario& sc, double t, int beam, const std::vector<cd>& amps,
                            bool with_clutter, std::mt19937_64& rng) const;
  double patchBeamFraction(const ClutterPatch& c, double beam_az) const;
  static cf cnormal(std::mt19937_64& rng);  // CN(0,1)
  RadarParams p_;
  ClutterModel clutter_;
  std::mt19937_64 rng_;
  std::vector<cf> pulse_;
  std::size_t nfft_;
  FFTPlan plan_;
  std::vector<cf> pulse_spec_;
  std::vector<double> freq_;  // FFT kutusu frekanslari [Hz]
};

}  // namespace radar
