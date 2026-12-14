#pragma once
// Takip basarim olcutleri: OSPA, RMSE, iz kimligi degisimi, kapsama, yanlis iz sayisi.
#include "radar/common.hpp"

#include <map>
#include <vector>

namespace radar::trk {

// OSPA (Schuhmacher vd., 2008), kesme c, derece p.
double ospa(const std::vector<Eigen::Vector2d>& X, const std::vector<Eigen::Vector2d>& Y, double c,
            double p);

struct TruthPoint { int id; Eigen::Vector4d x; };
struct TrackPoint { int id; Eigen::Vector4d x; };

// Tarama tarama biriktiren degerlendirici. Her taramada gercek ve dogrulanmis izler
// Macar algoritmasiyla eslenir (esik: assoc_dist).
class TrackEvaluator {
 public:
  explicit TrackEvaluator(double assoc_dist = 150.0, double ospa_c = 200.0)
      : assoc_dist_(assoc_dist), ospa_c_(ospa_c) {}
  void add(double t, const std::vector<TruthPoint>& truth, const std::vector<TrackPoint>& tracks);

  double meanOspa() const;
  double posRmse() const;
  double velRmse() const;
  double coverage() const;        // gercek-tarama eslesme orani
  double falseTracksPerScan() const;
  int idSwitches() const { return id_switches_; }
  const std::vector<double>& ospaSeries() const { return ospa_; }
  // Hedef bazinda konum RMSE
  std::map<int, double> perTargetPosRmse() const;

 private:
  double assoc_dist_, ospa_c_;
  std::vector<double> ospa_;
  double sq_pos_ = 0, sq_vel_ = 0;
  long n_assoc_ = 0, n_truth_ = 0, n_false_ = 0, n_scans_ = 0;
  int id_switches_ = 0;
  std::map<int, int> last_track_of_truth_;
  std::map<int, std::pair<double, long>> per_target_;
};

}  // namespace radar::trk
