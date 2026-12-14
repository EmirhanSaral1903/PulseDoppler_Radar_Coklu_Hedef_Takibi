#pragma once
// Hareket modelleri (CV, bilinen donus hizli CT) ve kutupsal + Doppler olcum modeli.
// Durum: x = [px, vx, py, vy]. Olcum: z = [menzil, azimut, menzil hizi].
#include "radar/common.hpp"

#include <string>

namespace radar::trk {

using Vec4 = Eigen::Vector4d;
using Mat4 = Eigen::Matrix4d;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Mat34 = Eigen::Matrix<double, 3, 4>;

struct MotionModel {
  std::string name;
  double omega = 0.0;  // [rad/s]; 0 -> sabit hiz (CV)
  double q = 1.0;      // surekli beyaz ivme gurultusu spektral yogunlugu [m^2/s^3]
  Mat4 F(double T) const;
  Mat4 Q(double T) const;

  static MotionModel CV(double q) { return {"CV", 0.0, q}; }
  static MotionModel CT(double omega, double q) { return {omega > 0 ? "CT+" : "CT-", omega, q}; }
};

struct Measurement {
  Vec3 z;      // [r, az, rdot]
  Mat3 R;      // olcum kovaryansi
  double time = 0.0;
  double snr_db = 0.0;
};

Vec3 measure(const Vec4& x);           // h(x)
Mat34 measureJacobian(const Vec4& x);  // dh/dx
Vec3 innovation(const Vec3& z, const Vec3& zhat);  // aci sarmali fark

// Tek noktadan iz baslatma: konum kutupsaldan, hiz radyal bilesenden (teget bilesen
// bilinmiyor -> buyuk varyans).
void initFromMeasurement(const Measurement& m, double sigma_tangential, Vec4& x, Mat4& P);

// Ki-kare ters CDF (kucuk serbestlik dereceleri icin, Wilson-Hilferty + Newton)
double chi2inv(double p, int dof);
double chi2cdf(double x, int dof);

}  // namespace radar::trk
