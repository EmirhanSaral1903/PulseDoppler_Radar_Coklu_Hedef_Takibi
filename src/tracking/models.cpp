#include "radar/tracking/models.hpp"

#include <algorithm>

namespace radar::trk {

Mat4 MotionModel::F(double T) const {
  Mat4 F = Mat4::Identity();
  if (std::abs(omega) < 1e-9) {
    F(0, 1) = T;
    F(2, 3) = T;
    return F;
  }
  const double w = omega, s = std::sin(w * T), c = std::cos(w * T);
  F << 1, s / w, 0, -(1 - c) / w,
       0, c, 0, -s,
       0, (1 - c) / w, 1, s / w,
       0, s, 0, c;
  return F;
}

Mat4 MotionModel::Q(double T) const {
  Eigen::Matrix2d q1;
  q1 << T * T * T / 3.0, T * T / 2.0, T * T / 2.0, T;
  Mat4 Q = Mat4::Zero();
  Q.block<2, 2>(0, 0) = q * q1;
  Q.block<2, 2>(2, 2) = q * q1;
  return Q;
}

Vec3 measure(const Vec4& x) {
  const double r = std::hypot(x(0), x(2));
  return Vec3(r, std::atan2(x(0), x(2)), (x(0) * x(1) + x(2) * x(3)) / r);
}

Mat34 measureJacobian(const Vec4& x) {
  const double px = x(0), vx = x(1), py = x(2), vy = x(3);
  const double r2 = px * px + py * py, r = std::sqrt(r2);
  const double rd = (px * vx + py * vy) / r;
  Mat34 H = Mat34::Zero();
  H(0, 0) = px / r;
  H(0, 2) = py / r;
  H(1, 0) = py / r2;     // d atan2(px, py) / d px
  H(1, 2) = -px / r2;
  H(2, 0) = (vx - rd * px / r) / r;
  H(2, 1) = px / r;
  H(2, 2) = (vy - rd * py / r) / r;
  H(2, 3) = py / r;
  return H;
}

Vec3 innovation(const Vec3& z, const Vec3& zhat) {
  Vec3 v = z - zhat;
  v(1) = wrapAngle(v(1));
  return v;
}

void initFromMeasurement(const Measurement& m, double sig_t, Vec4& x, Mat4& P) {
  const double r = m.z(0), az = m.z(1), rd = m.z(2);
  const double s = std::sin(az), c = std::cos(az);
  x << r * s, rd * s, r * c, rd * c;
  // Konum kovaryansi: J diag(sr^2, saz^2) J^T
  Eigen::Matrix2d J;
  J << s, r * c, c, -r * s;  // d(px,py)/d(r,az)
  Eigen::Matrix2d Rp;
  Rp << m.R(0, 0), 0, 0, m.R(1, 1);
  const Eigen::Matrix2d Pp = J * Rp * J.transpose();
  // Hiz kovaryansi: radyal yonde sigma_rdot, teget yonde sig_t
  const Eigen::Vector2d u(s, c), t(c, -s);
  const Eigen::Matrix2d Pv = m.R(2, 2) * u * u.transpose() + sig_t * sig_t * t * t.transpose();
  P.setZero();
  P(0, 0) = Pp(0, 0); P(0, 2) = Pp(0, 1); P(2, 0) = Pp(1, 0); P(2, 2) = Pp(1, 1);
  P(1, 1) = Pv(0, 0); P(1, 3) = Pv(0, 1); P(3, 1) = Pv(1, 0); P(3, 3) = Pv(1, 1);
}

namespace {
// Duzenlenmis alt gamma fonksiyonu P(a, x) (seri / surekli kesir)
double gammaP(double a, double x) {
  if (x <= 0) return 0.0;
  const double gln = std::lgamma(a);
  if (x < a + 1.0) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 500; ++n) {
      ap += 1.0; del *= x / ap; sum += del;
      if (std::abs(del) < std::abs(sum) * 1e-14) break;
    }
    return sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1.0 - a, c = 1.0 / 1e-300, d = 1.0 / b, h = d;
  for (int i = 1; i < 500; ++i) {
    const double an = -i * (i - a);
    b += 2.0;
    d = an * d + b; if (std::abs(d) < 1e-300) d = 1e-300;
    c = b + an / c; if (std::abs(c) < 1e-300) c = 1e-300;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) < 1e-14) break;
  }
  return 1.0 - std::exp(-x + a * std::log(x) - gln) * h;
}
}  // namespace

double chi2cdf(double x, int dof) { return gammaP(dof / 2.0, x / 2.0); }

double chi2inv(double p, int k) {
  // Wilson-Hilferty baslangici + bisection ile inceltme
  double lo = 0.0, hi = std::max(1.0, 10.0 * k);
  while (chi2cdf(hi, k) < p) hi *= 2.0;
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    (chi2cdf(mid, k) < p ? lo : hi) = mid;
  }
  return 0.5 * (lo + hi);
}

}  // namespace radar::trk
