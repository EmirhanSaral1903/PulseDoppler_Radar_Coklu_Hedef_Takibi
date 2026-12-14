#include "radar/tracking/imm.hpp"

namespace radar::trk {

double gaussianLikelihood(const Vec3& nu, const Mat3& S) {
  const Eigen::LDLT<Mat3> ldlt(S);
  const double d2 = nu.dot(ldlt.solve(nu));
  const double det = S.determinant();
  return std::exp(-0.5 * d2) / std::sqrt(std::pow(2.0 * kPi, 3) * std::max(det, 1e-300));
}

IMM::IMM(std::vector<MotionModel> models, const Eigen::MatrixXd& tpm, const Vec4& x0, const Mat4& P0)
    : models_(std::move(models)), tpm_(tpm) {
  const int r = static_cast<int>(models_.size());
  mu_ = Eigen::VectorXd::Constant(r, 1.0 / r);
  cbar_ = mu_;
  xs_.assign(r, x0);
  Ps_.assign(r, P0);
}

void IMM::predict(double T) {
  const int r = numModels();
  // 1) Karisim (mixing)
  cbar_ = tpm_.transpose() * mu_;
  std::vector<Vec4> x0(r);
  std::vector<Mat4> P0(r);
  for (int j = 0; j < r; ++j) {
    x0[j].setZero();
    for (int i = 0; i < r; ++i) x0[j] += tpm_(i, j) * mu_(i) / cbar_(j) * xs_[i];
    P0[j].setZero();
    for (int i = 0; i < r; ++i) {
      const double w = tpm_(i, j) * mu_(i) / cbar_(j);
      const Vec4 d = xs_[i] - x0[j];
      P0[j] += w * (Ps_[i] + d * d.transpose());
    }
  }
  // 2) Model bazli ongoru
  for (int j = 0; j < r; ++j) {
    const Mat4 F = models_[j].F(T);
    xs_[j] = F * x0[j];
    Ps_[j] = F * P0[j] * F.transpose() + models_[j].Q(T);
  }
}

void IMM::combine(Vec4& x, Mat4& P) const {
  // Guncellemeden once cbar, sonra mu agirliklari kullanilir; mu_ her zaman gecerli agirlik.
  x.setZero();
  for (int j = 0; j < numModels(); ++j) x += mu_(j) * xs_[j];
  P.setZero();
  for (int j = 0; j < numModels(); ++j) {
    const Vec4 d = xs_[j] - x;
    P += mu_(j) * (Ps_[j] + d * d.transpose());
  }
}

PredictedMeas IMM::predictedMeasurement() const {
  // Ongoru asamasinda agirlik cbar'dir
  Vec4 x = Vec4::Zero();
  for (int j = 0; j < numModels(); ++j) x += cbar_(j) * xs_[j];
  Mat4 P = Mat4::Zero();
  for (int j = 0; j < numModels(); ++j) {
    const Vec4 d = xs_[j] - x;
    P += cbar_(j) * (Ps_[j] + d * d.transpose());
  }
  PredictedMeas pm;
  pm.zhat = measure(x);
  pm.H = measureJacobian(x);
  pm.HPHt = pm.H * P * pm.H.transpose();
  return pm;
}

void IMM::update(const Measurement& m) {
  const int r = numModels();
  Eigen::VectorXd lik(r);
  for (int j = 0; j < r; ++j) {
    const Mat34 H = measureJacobian(xs_[j]);
    const Mat3 S = H * Ps_[j] * H.transpose() + m.R;
    const Vec3 nu = innovation(m.z, measure(xs_[j]));
    const Eigen::Matrix<double, 4, 3> K = Ps_[j] * H.transpose() * S.inverse();
    xs_[j] += K * nu;
    // Joseph formu (sayisal kararlilik)
    const Mat4 IKH = Mat4::Identity() - K * H;
    Ps_[j] = IKH * Ps_[j] * IKH.transpose() + K * m.R * K.transpose();
    lik(j) = gaussianLikelihood(nu, S);
  }
  Eigen::VectorXd w = lik.cwiseProduct(cbar_);
  const double sum = w.sum();
  mu_ = sum > 1e-300 ? Eigen::VectorXd(w / sum) : cbar_;
}

void IMM::updatePDA(const std::vector<Measurement>& zs, const std::vector<double>& beta, double pd,
                    double pg, double lambda) {
  const int r = numModels();
  const int m = static_cast<int>(zs.size());
  if (m == 0 || beta[0] >= 1.0 - 1e-12) { missed(); return; }
  // Ortak olcum kovaryansi: beta agirlikli ortalama R
  Mat3 Rbar = Mat3::Zero();
  double bsum = 0.0;
  for (int i = 0; i < m; ++i) { Rbar += beta[i + 1] * zs[i].R; bsum += beta[i + 1]; }
  Rbar /= std::max(bsum, 1e-12);

  Eigen::VectorXd lik(r);
  for (int j = 0; j < r; ++j) {
    const Mat34 H = measureJacobian(xs_[j]);
    const Vec3 zhat = measure(xs_[j]);
    const Mat3 HPH = H * Ps_[j] * H.transpose();
    const Mat3 S = HPH + Rbar;
    const Eigen::Matrix<double, 4, 3> K = Ps_[j] * H.transpose() * S.inverse();
    Vec3 nu_c = Vec3::Zero();
    Mat3 spread = Mat3::Zero();
    double l = (1.0 - pd * pg);
    for (int i = 0; i < m; ++i) {
      const Vec3 nu = innovation(zs[i].z, zhat);
      nu_c += beta[i + 1] * nu;
      spread += beta[i + 1] * nu * nu.transpose();
      l += pd / lambda * gaussianLikelihood(nu, HPH + zs[i].R);
    }
    lik(j) = l;
    const Mat4 Pc = Ps_[j] - K * S * K.transpose();
    xs_[j] += K * nu_c;
    Ps_[j] = beta[0] * Ps_[j] + (1.0 - beta[0]) * Pc +
             K * (spread - nu_c * nu_c.transpose()) * K.transpose();
  }
  Eigen::VectorXd w = lik.cwiseProduct(cbar_);
  const double sum = w.sum();
  mu_ = sum > 1e-300 ? Eigen::VectorXd(w / sum) : cbar_;
}

void IMM::missed() { mu_ = cbar_; }

Vec4 IMM::x() const { Vec4 x; Mat4 P; combine(x, P); return x; }
Mat4 IMM::P() const { Vec4 x; Mat4 P; combine(x, P); return P; }

}  // namespace radar::trk
