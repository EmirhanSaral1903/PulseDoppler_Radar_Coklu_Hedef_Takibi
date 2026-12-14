#pragma once
// Cok hedefli izleyici: kapilama, GNN (Macar) veya JPDA iliskilendirme, EKF veya IMM
// filtreleme, M/N iz dogrulama, silme ve tek noktadan iz baslatma.
#include "radar/tracking/imm.hpp"

#include <deque>
#include <string>

namespace radar::trk {

enum class Association { GNN, JPDA };

struct TrackerConfig {
  Association assoc = Association::GNN;
  bool use_imm = true;
  // EKF (tek model) icin ivme gurultusu; IMM icin modeller asagida
  double q_ekf = 4.0;
  double q_cv = 0.5;          // IMM: dusuk gurultulu CV
  double q_ct = 1.0;          // IMM: CT modelleri
  double omega_ct = deg2rad(5.0);
  double p_stay = 0.90;       // IMM gecis matrisi kosegeni
  double gate_prob = 0.999;   // PG
  double pd = 0.85;           // tespit olasiligi
  double clutter_density = 1e-9;  // [1 / (m * rad * m/s)]
  int confirm_m = 3, confirm_n = 4;
  int max_misses_tentative = 2;
  int max_misses_confirmed = 3;
  double init_sigma_tangential = 250.0;  // [m/s]
  double max_range = 12500.0;
  double max_abs_azimuth = deg2rad(35.0);
  int jpda_max_hypotheses = 200000;
  // Doppler kor bolgesi: ongorulen |rdot| bu degerin altindaysa iz MTI centigindedir;
  // tespit edilememesi "kayip" sayilmaz (en fazla max_blind_coast tarama).
  double blind_speed = 0.0;
  int max_blind_coast = 12;
};

enum class TrackStatus { Tentative, Confirmed };

struct Track {
  int id = 0;
  IMM filter;
  TrackStatus status = TrackStatus::Tentative;
  std::deque<bool> hits;   // son N tarama
  int consecutive_misses = 0;
  int blind_coast = 0;     // kor bolgede ardisik tespitsiz tarama
  int age = 0;
  double t_birth = 0.0;
  bool updated_this_scan = false;
};

class Tracker {
 public:
  explicit Tracker(const TrackerConfig& cfg);
  void step(double t, const std::vector<Measurement>& meas);
  const std::vector<Track>& tracks() const { return tracks_; }
  std::string name() const;
  const TrackerConfig& config() const { return cfg_; }
  double lastStepSeconds() const { return last_step_s_; }

 private:
  IMM makeFilter(const Vec4& x, const Mat4& P) const;
  void associateGNN(const std::vector<Measurement>& z, std::vector<char>& used);
  void associateJPDA(const std::vector<Measurement>& z, std::vector<char>& used);
  void manage(const std::vector<Measurement>& z, const std::vector<char>& used, double t);

  TrackerConfig cfg_;
  std::vector<Track> tracks_;
  int next_id_ = 1;
  double t_last_ = -1.0;
  double gamma_ = 0.0;  // kapi esigi (ki-kare, 3 sd)
  double last_step_s_ = 0.0;
  // Her iz icin bu taramadaki ongorulen olcum (iliskilendirme ve kapi testi icin)
  std::vector<PredictedMeas> pred_;
};

}  // namespace radar::trk
