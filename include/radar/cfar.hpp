#pragma once
// CFAR dedektorleri ve tespit cikarimi (tepe bulma, alt-hucre interpolasyonu, monopuls aci).
#include "radar/common.hpp"
#include "radar/params.hpp"
#include "radar/processing.hpp"

#include <string>

namespace radar {

enum class CfarType { CA, OS, GO };

struct CfarConfig {
  CfarType type = CfarType::CA;
  double pfa = 1e-6;
  // CA/GO: menzil x Doppler penceresi (train_doppler = 0 -> yalnizca menzil). OS: yalnizca menzil.
  // Varsayilan menzil-boyunca 1B: kargasa artigi sifir-Doppler cevresinde dar bir sirt
  // olusturur; Doppler'de egitim hucresi almak bu sirtta esigi dusurur (bkz. README).
  int guard_range = 3, train_range = 12;
  int guard_doppler = 0, train_doppler = 0;
  double os_k_fraction = 0.75;
  // Sifir-Doppler centigi: |d - Nd/2| <= notch_bins olan satirlar test edilmez (-1: kapali)
  int notch_bins = 1;
};

// Kare-yasa dedektor, ustel dagilimli gurultu icin teorik esik carpanlari.
double caAlpha(int n_train, double pfa);
double osPfa(int n, int k, double alpha);
double osAlpha(int n, int k, double pfa);

struct CfarResult {
  FMatRM threshold;                       // gecersiz hucrelerde +inf
  Eigen::Matrix<uint8_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> mask;
  int num_detections = 0;
};

// power: Nd x Nr (satir = Doppler, dairesel), gurultu tabaninda ortalama ~1.
CfarResult runCfar(const FMatRM& power, const CfarConfig& cfg);

struct Detection {
  int beam = -1;
  int rbin = 0, dbin = 0;
  double range = 0, range_rate = 0, azimuth = 0;  // [m], [m/s], [rad]
  double snr_db = 0;
  double var_range = 0, var_range_rate = 0, var_azimuth = 0;
  double time = 0;
};

// Maske uzerinde yerel tepeleri bulur, menzil/Doppler'de log-parabol interpolasyonu
// yapar, monopuls orani Re(Delta/Sigma) ile azimut kestirir ve olcum varyanslarini
// SNR'den (CRLB benzeri) hesaplar. Ayrica guclu bir tepenin menzil yan loblarini atar.
std::vector<Detection> extractDetections(const RDMap& rd, const CfarResult& cfar,
                                         const SignalProcessor& sp, int beam, double beam_az,
                                         double time);

// Komsu huzmelerden gelen ayni hedefe ait tespitleri birlestirir (en yuksek SNR kalir).
std::vector<Detection> mergeBeamDetections(std::vector<Detection> dets, const RadarParams& p);

}  // namespace radar
