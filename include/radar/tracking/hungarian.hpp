#pragma once
// Macar (Kuhn-Munkres) algoritmasi, O(n^2 m), dikdortgen maliyet matrisleri (satir <= sutun
// olmasi gerekmez; ic tarafta tamamlanir).
#include <Eigen/Dense>
#include <vector>

namespace radar::trk {

// cost: n x m. Donus: her satir icin atanan sutun (-1: atanmadi). Toplam maliyet en kucuk.
std::vector<int> hungarian(const Eigen::MatrixXd& cost, double* total_cost = nullptr);

}  // namespace radar::trk
