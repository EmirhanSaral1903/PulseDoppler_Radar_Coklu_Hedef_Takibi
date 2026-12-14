#pragma once
// Ortak tipler, sabitler ve yardimci fonksiyonlar.
#include <Eigen/Dense>
#include <cmath>
#include <complex>
#include <vector>

namespace radar {

using cf = std::complex<float>;
using cd = std::complex<double>;

// Satir-oncelikli kompleks matris: satir = darbe (yavas zaman), sutun = hizli zaman ornegi.
using CMatRM = Eigen::Matrix<cf, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using FMatRM = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using CVec = Eigen::Matrix<cf, Eigen::Dynamic, 1>;
using FVec = Eigen::Matrix<float, Eigen::Dynamic, 1>;

constexpr double kC = 299792458.0;        // isik hizi [m/s]
constexpr double kBoltzmann = 1.380649e-23;
constexpr double kT0 = 290.0;             // referans gurultu sicakligi [K]
constexpr double kPi = 3.14159265358979323846;

inline double db2lin(double db) { return std::pow(10.0, db / 10.0); }
inline double lin2db(double x) { return 10.0 * std::log10(x); }
inline double deg2rad(double d) { return d * kPi / 180.0; }
inline double rad2deg(double r) { return r * 180.0 / kPi; }

// Aciyi (-pi, pi] araligina sar.
inline double wrapAngle(double a) {
  while (a > kPi) a -= 2.0 * kPi;
  while (a <= -kPi) a += 2.0 * kPi;
  return a;
}

inline bool isPow2(std::size_t n) { return n && !(n & (n - 1)); }
inline std::size_t nextPow2(std::size_t n) {
  std::size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

}  // namespace radar
