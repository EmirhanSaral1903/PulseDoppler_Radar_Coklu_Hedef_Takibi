#pragma once
// Minimal .npy (NumPy v1.0) okuyucu/yazici: <f4, <f8, <c8 ve C-sirali diziler.
// Python tarafi np.load ile dogrudan okur.
#include <complex>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace radar::npy {

template <typename T> inline const char* descr();
template <> inline const char* descr<float>() { return "<f4"; }
template <> inline const char* descr<double>() { return "<f8"; }
template <> inline const char* descr<std::complex<float>>() { return "<c8"; }
template <> inline const char* descr<std::complex<double>>() { return "<c16"; }
template <> inline const char* descr<int32_t>() { return "<i4"; }

template <typename T>
void save(const std::string& path, const T* data, const std::vector<std::size_t>& shape) {
  std::ostringstream h;
  h << "{'descr': '" << descr<T>() << "', 'fortran_order': False, 'shape': (";
  std::size_t n = 1;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    h << shape[i] << (shape.size() == 1 || i + 1 < shape.size() ? ", " : "");
    n *= shape[i];
  }
  h << "), }";
  std::string hs = h.str();
  const std::size_t total = 10 + hs.size() + 1;
  hs.append((64 - total % 64) % 64, ' ');
  hs.push_back('\n');
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Dosya acilamadi: " + path);
  const char magic[] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
  f.write(magic, 8);
  const uint16_t hl = static_cast<uint16_t>(hs.size());
  f.put(static_cast<char>(hl & 0xff));
  f.put(static_cast<char>(hl >> 8));
  f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n * sizeof(T)));
}

// Eigen satir-oncelikli matris kolayligi
template <typename M>
void saveMatrix(const std::string& path, const M& m) {
  save(path, m.data(), {static_cast<std::size_t>(m.rows()), static_cast<std::size_t>(m.cols())});
}

struct Array {
  std::string descr;
  std::vector<std::size_t> shape;
  std::vector<char> bytes;
  std::size_t size() const {
    std::size_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

inline Array load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Dosya acilamadi: " + path);
  char magic[8];
  f.read(magic, 8);
  if (std::string(magic + 1, 5) != "NUMPY") throw std::runtime_error("NPY degil: " + path);
  uint32_t hl = 0;
  if (magic[6] == 1) {
    unsigned char b[2];
    f.read(reinterpret_cast<char*>(b), 2);
    hl = b[0] | (b[1] << 8);
  } else {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    hl = b[0] | (b[1] << 8) | (b[2] << 16) | (uint32_t(b[3]) << 24);
  }
  std::string h(hl, ' ');
  f.read(h.data(), hl);
  Array a;
  auto dpos = h.find("'descr'");
  auto q1 = h.find('\'', h.find(':', dpos));
  auto q2 = h.find('\'', q1 + 1);
  a.descr = h.substr(q1 + 1, q2 - q1 - 1);
  if (h.find("'fortran_order': True") != std::string::npos)
    throw std::runtime_error("Fortran sirali NPY desteklenmiyor");
  auto s1 = h.find('(', h.find("'shape'"));
  auto s2 = h.find(')', s1);
  std::stringstream ss(h.substr(s1 + 1, s2 - s1 - 1));
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok.find_first_not_of(' ') == std::string::npos) continue;
    a.shape.push_back(std::stoull(tok));
  }
  std::size_t esz = 0;
  if (a.descr == "<f4" || a.descr == "<i4") esz = 4;
  else if (a.descr == "<f8" || a.descr == "<c8" || a.descr == "<i8") esz = 8;
  else if (a.descr == "<c16") esz = 16;
  else if (a.descr == "<i2") esz = 2;
  else throw std::runtime_error("Desteklenmeyen dtype: " + a.descr);
  a.bytes.resize(a.size() * esz);
  f.read(a.bytes.data(), static_cast<std::streamsize>(a.bytes.size()));
  return a;
}

}  // namespace radar::npy
