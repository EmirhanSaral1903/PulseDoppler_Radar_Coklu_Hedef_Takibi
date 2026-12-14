#pragma once
// IMM (Interacting Multiple Model) kestiricisi; her model bir EKF'dir.
// Tek modelle kurulursa klasik EKF'ye indirgenir.
// Desteklenen guncellemeler: tek olcum (GNN), olasiliksal veri iliskilendirme (PDA/JPDA)
// ve kayip (olcum yok).
#include "radar/tracking/models.hpp"

#include <vector>

namespace radar::trk {

struct PredictedMeas {
  Vec3 zhat;
  Mat3 HPHt;   // S = HPHt + R
  Mat34 H;
};

class IMM {
 public:
  IMM() = default;
  IMM(std::vector<MotionModel> models, const Eigen::MatrixXd& tpm, const Vec4& x0, const Mat4& P0);

  void predict(double T);
  // Birlesik tahmin uzerinden ongorulen olcum (kapilama ve iliskilendirme icin)
  PredictedMeas predictedMeasurement() const;
  // Tek olcumle EKF guncellemesi (her model) + model olasiliklarinin guncellenmesi
  void update(const Measurement& m);
  // PDA guncellemesi: beta[0] = hicbir olcum dogru degil, beta[i+1] -> zs[i]
  void updatePDA(const std::vector<Measurement>& zs, const std::vector<double>& beta, double pd,
                 double pg, double clutter_density);
  void missed();  // olcum yok: tahmin = sonsal, mu = c_bar

  Vec4 x() const;
  Mat4 P() const;
  const Eigen::VectorXd& mu() const { return mu_; }
  int numModels() const { return static_cast<int>(models_.size()); }
  const std::vector<MotionModel>& models() const { return models_; }

 private:
  void combine(Vec4& x, Mat4& P) const;
  std::vector<MotionModel> models_;
  Eigen::MatrixXd tpm_;      // pi_ij = P(model j | model i)
  Eigen::VectorXd mu_, cbar_;
  std::vector<Vec4> xs_;
  std::vector<Mat4> Ps_;
};

double gaussianLikelihood(const Vec3& nu, const Mat3& S);

}  // namespace radar::trk
