#pragma once
// Sinyal isleme zinciri: darbe sikistirma (uyumlu filtre) -> MTI -> kose donusu ->
// Doppler filtre bankasi -> menzil-Doppler haritasi.
// Tum asamalar gurultu gucunu 1'de tutacak sekilde normalize edilir; bu sayede
// haritadaki her hucrenin degeri dogrudan SNR'dir.
#include "radar/common.hpp"
#include "radar/fft.hpp"
#include "radar/params.hpp"
#include "radar/scene.hpp"
#include "radar/waveform.hpp"

namespace radar {

struct StageTimes {
  double pulse_compression = 0, mti = 0, doppler = 0, power = 0;  // [s], birikimli
  int calls = 0;
};

struct RDMap {
  CMatRM sum;    // Nd x Nr, satir = Doppler (fftshift'li), sutun = menzil
  CMatRM diff;
  FMatRM power;  // |sum|^2
};

class SignalProcessor {
 public:
  explicit SignalProcessor(const RadarParams& p);

  CMatRM pulseCompress(const CMatRM& raw) const;   // P x Ns -> P x Nr
  CMatRM mti(const CMatRM& x) const;               // P x Nr -> P' x Nr
  CMatRM doppler(const CMatRM& x) const;           // P' x Nr -> Nd x Nr
  static FMatRM power(const CMatRM& x);

  // Tam zincir (Sigma + Delta). times != nullptr ise asama sureleri biriktirilir.
  RDMap process(const BeamCube& cube, StageTimes* times = nullptr) const;
  // MTI'siz (karsilastirma icin)
  RDMap processNoMTI(const BeamCube& cube) const;

  // Eksenler
  double rangeOfBin(double rbin) const { return rbin * p_.range_bin(); }
  double dopplerOfBin(double dbin) const;   // [Hz], dbin fftshift'li satir indeksi
  double rangeRateOfBin(double dbin) const { return -dopplerOfBin(dbin) * p_.lambda() / 2.0; }

  const RadarParams& params() const { return p_; }
  const MatchedFilter& matchedFilter() const { return mf_; }
  int mtiOutputPulses() const { return mti_out_; }
  // MTI + Doppler penceresinin hiz cevabi (dB, gurultuye gore normalize), test/grafik icin
  std::vector<double> mtiVelocityResponseDb(const std::vector<double>& velocities) const;

 private:
  RadarParams p_;
  MatchedFilter mf_;
  FFTPlan dop_plan_;
  int nr_, nd_, mti_out_;
  std::vector<float> dop_win_;  // sum(w^2) = 1
  Eigen::MatrixXcf mti_Q_;      // "dc" modu: polinom alt uzayinin ortonormal tabani (P x q)
  float mti_scale_ = 1.0f;
};

}  // namespace radar
