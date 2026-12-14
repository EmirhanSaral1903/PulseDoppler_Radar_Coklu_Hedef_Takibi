#include "radar/tracking/metrics.hpp"

#include "radar/tracking/hungarian.hpp"

#include <algorithm>

namespace radar::trk {

double ospa(const std::vector<Eigen::Vector2d>& X, const std::vector<Eigen::Vector2d>& Y, double c,
            double p) {
  const std::size_t m = X.size(), n = Y.size();
  if (m == 0 && n == 0) return 0.0;
  if (m == 0 || n == 0) return c;
  const bool swap = m > n;
  const auto& A = swap ? Y : X;
  const auto& B = swap ? X : Y;
  const std::size_t mm = A.size(), nn = B.size();
  Eigen::MatrixXd C(mm, nn);
  for (std::size_t i = 0; i < mm; ++i)
    for (std::size_t j = 0; j < nn; ++j) C(i, j) = std::pow(std::min(c, (A[i] - B[j]).norm()), p);
  double cost = 0.0;
  hungarian(C, &cost);
  const double total = cost + std::pow(c, p) * static_cast<double>(nn - mm);
  return std::pow(total / static_cast<double>(nn), 1.0 / p);
}

void TrackEvaluator::add(double, const std::vector<TruthPoint>& truth, const std::vector<TrackPoint>& tracks) {
  std::vector<Eigen::Vector2d> X, Y;
  for (const auto& g : truth) X.emplace_back(g.x(0), g.x(2));
  for (const auto& t : tracks) Y.emplace_back(t.x(0), t.x(2));
  ospa_.push_back(ospa(X, Y, ospa_c_, 2.0));
  ++n_scans_;
  n_truth_ += static_cast<long>(truth.size());

  std::vector<char> track_used(tracks.size(), 0);
  if (!truth.empty() && !tracks.empty()) {
    const double BIG = 1e9;
    Eigen::MatrixXd C(truth.size(), tracks.size());
    for (std::size_t i = 0; i < truth.size(); ++i)
      for (std::size_t j = 0; j < tracks.size(); ++j) {
        // Konum kapisi + hiz farki (kesisen hedeflerde konum tek basina belirsizdir)
        const double d = (X[i] - Y[j]).norm();
        const double dv = std::hypot(truth[i].x(1) - tracks[j].x(1), truth[i].x(3) - tracks[j].x(3));
        C(i, j) = d < assoc_dist_ ? d + 5.0 * dv : BIG;
      }
    const auto a = hungarian(C);
    for (std::size_t i = 0; i < truth.size(); ++i) {
      const int j = a[i];
      if (j < 0 || C(i, j) >= BIG) continue;
      track_used[j] = 1;
      const auto& g = truth[i].x;
      const auto& e = tracks[j].x;
      const double ep = (g - e)(0) * (g - e)(0) + (g - e)(2) * (g - e)(2);
      const double ev = (g - e)(1) * (g - e)(1) + (g - e)(3) * (g - e)(3);
      sq_pos_ += ep;
      sq_vel_ += ev;
      ++n_assoc_;
      auto& pt = per_target_[truth[i].id];
      pt.first += ep;
      pt.second += 1;
      auto it = last_track_of_truth_.find(truth[i].id);
      if (it != last_track_of_truth_.end() && it->second != tracks[j].id) ++id_switches_;
      last_track_of_truth_[truth[i].id] = tracks[j].id;
    }
  }
  n_false_ += static_cast<long>(std::count(track_used.begin(), track_used.end(), 0));
}

double TrackEvaluator::meanOspa() const {
  if (ospa_.empty()) return 0.0;
  double s = 0;
  for (double v : ospa_) s += v;
  return s / ospa_.size();
}
double TrackEvaluator::posRmse() const { return n_assoc_ ? std::sqrt(sq_pos_ / n_assoc_) : 0.0; }
double TrackEvaluator::velRmse() const { return n_assoc_ ? std::sqrt(sq_vel_ / n_assoc_) : 0.0; }
double TrackEvaluator::coverage() const { return n_truth_ ? double(n_assoc_) / n_truth_ : 0.0; }
double TrackEvaluator::falseTracksPerScan() const { return n_scans_ ? double(n_false_) / n_scans_ : 0.0; }

std::map<int, double> TrackEvaluator::perTargetPosRmse() const {
  std::map<int, double> m;
  for (const auto& [id, v] : per_target_) m[id] = std::sqrt(v.first / std::max(1L, v.second));
  return m;
}

}  // namespace radar::trk
