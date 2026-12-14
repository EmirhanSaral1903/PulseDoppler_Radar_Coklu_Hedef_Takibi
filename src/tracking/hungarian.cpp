#include "radar/tracking/hungarian.hpp"

#include <limits>

namespace radar::trk {

std::vector<int> hungarian(const Eigen::MatrixXd& cost_in, double* total) {
  const int n0 = static_cast<int>(cost_in.rows()), m0 = static_cast<int>(cost_in.cols());
  if (n0 == 0) { if (total) *total = 0; return {}; }
  // Satir <= sutun olacak sekilde gerekirse transpoze et
  const bool tr = n0 > m0;
  const Eigen::MatrixXd a = tr ? Eigen::MatrixXd(cost_in.transpose()) : cost_in;
  const int n = static_cast<int>(a.rows()), m = static_cast<int>(a.cols());
  const double INF = std::numeric_limits<double>::infinity();
  // Potansiyel tabanli klasik uygulama (1-indeksli)
  std::vector<double> u(n + 1, 0), v(m + 1, 0);
  std::vector<int> p(m + 1, 0), way(m + 1, 0);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(m + 1, INF);
    std::vector<char> used(m + 1, false);
    do {
      used[j0] = true;
      const int i0 = p[j0];
      double delta = INF;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[j]) continue;
        const double cur = a(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  std::vector<int> row_to_col(n, -1);
  for (int j = 1; j <= m; ++j)
    if (p[j]) row_to_col[p[j] - 1] = j - 1;
  double tot = 0;
  for (int i = 0; i < n; ++i)
    if (row_to_col[i] >= 0) tot += a(i, row_to_col[i]);
  if (total) *total = tot;
  if (!tr) return row_to_col;
  std::vector<int> res(n0, -1);
  for (int i = 0; i < n; ++i)
    if (row_to_col[i] >= 0) res[row_to_col[i]] = i;
  return res;
}

}  // namespace radar::trk
