#include "radar/tracking/tracker.hpp"

#include "radar/tracking/hungarian.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <numeric>

namespace radar::trk {

namespace {
struct Gated {
  int meas;
  double d2;
  double logdet;
  double lik;  // N(nu; 0, S)
};

std::vector<Gated> gate(const PredictedMeas& pm, const std::vector<Measurement>& z, double gamma) {
  std::vector<Gated> g;
  for (int k = 0; k < static_cast<int>(z.size()); ++k) {
    const Mat3 S = pm.HPHt + z[k].R;
    const Vec3 nu = innovation(z[k].z, pm.zhat);
    const Eigen::LDLT<Mat3> ldlt(S);
    const double d2 = nu.dot(ldlt.solve(nu));
    if (d2 < gamma) {
      const double det = S.determinant();
      g.push_back({k, d2, std::log(det), std::exp(-0.5 * d2) / std::sqrt(std::pow(2 * kPi, 3) * det)});
    }
  }
  return g;
}
}  // namespace

Tracker::Tracker(const TrackerConfig& cfg) : cfg_(cfg) { gamma_ = chi2inv(cfg.gate_prob, 3); }

std::string Tracker::name() const {
  return std::string(cfg_.use_imm ? "IMM" : "EKF") + "+" +
         (cfg_.assoc == Association::GNN ? "GNN" : "JPDA");
}

IMM Tracker::makeFilter(const Vec4& x, const Mat4& P) const {
  if (!cfg_.use_imm) {
    return IMM({MotionModel::CV(cfg_.q_ekf)}, Eigen::MatrixXd::Identity(1, 1), x, P);
  }
  std::vector<MotionModel> m = {MotionModel::CV(cfg_.q_cv), MotionModel::CT(cfg_.omega_ct, cfg_.q_ct),
                                MotionModel::CT(-cfg_.omega_ct, cfg_.q_ct)};
  Eigen::MatrixXd tpm = Eigen::MatrixXd::Constant(3, 3, (1.0 - cfg_.p_stay) / 2.0);
  tpm.diagonal().setConstant(cfg_.p_stay);
  IMM f(m, tpm, x, P);
  return f;
}

void Tracker::step(double t, const std::vector<Measurement>& z) {
  const auto t0 = std::chrono::steady_clock::now();
  const double T = t_last_ < 0 ? 0.0 : t - t_last_;
  t_last_ = t;
  pred_.clear();
  for (auto& tr : tracks_) {
    if (T > 0) tr.filter.predict(T);
    tr.age++;
    tr.updated_this_scan = false;
    pred_.push_back(tr.filter.predictedMeasurement());
  }
  std::vector<char> used(z.size(), 0);
  if (!tracks_.empty()) {
    if (cfg_.assoc == Association::GNN) associateGNN(z, used);
    else associateJPDA(z, used);
  }
  manage(z, used, t);
  last_step_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void Tracker::associateGNN(const std::vector<Measurement>& z, std::vector<char>& used) {
  const int nT = static_cast<int>(tracks_.size()), nM = static_cast<int>(z.size());
  const double BIG = 1e9;
  Eigen::MatrixXd C = Eigen::MatrixXd::Constant(nT + nM, nM + nT, BIG);
  std::vector<std::vector<Gated>> G(nT);
  for (int i = 0; i < nT; ++i) {
    G[i] = gate(pred_[i], z, gamma_);
    double best_logdet = 0.0, best = 1e300;
    for (const auto& g : G[i]) {
      C(i, g.meas) = g.d2 + g.logdet;
      if (g.d2 + g.logdet < best) { best = g.d2 + g.logdet; best_logdet = g.logdet; }
    }
    // Kayip maliyeti: kapi esigi + ln|S| -> d2 < gamma olan olcum her zaman tercih edilir
    C(i, nM + i) = gamma_ + best_logdet;
  }
  for (int k = 0; k < nM; ++k) C(nT + k, k) = 0.0;  // olcum atanmadi (yeni iz / yanlis alarm)
  C.bottomRightCorner(nM, nT).setZero();
  const auto a = hungarian(C);
  for (int i = 0; i < nT; ++i) {
    auto& tr = tracks_[i];
    const int k = a[i];
    if (k >= 0 && k < nM && C(i, k) < BIG / 2) {
      tr.filter.update(z[k]);
      used[k] = 1;
      tr.updated_this_scan = true;
    } else {
      tr.filter.missed();
    }
  }
}

void Tracker::associateJPDA(const std::vector<Measurement>& z, std::vector<char>& used) {
  const int nT = static_cast<int>(tracks_.size());
  const double pd = cfg_.pd, pg = cfg_.gate_prob, lam = cfg_.clutter_density;
  std::vector<std::vector<Gated>> G(nT);
  for (int i = 0; i < nT; ++i) G[i] = gate(pred_[i], z, gamma_);

  // Kumeler: ortak olcum paylasan izler (birlesim-bul)
  std::vector<int> parent(nT);
  std::iota(parent.begin(), parent.end(), 0);
  std::function<int(int)> find = [&](int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
  std::vector<int> owner(z.size(), -1);
  for (int i = 0; i < nT; ++i)
    for (const auto& g : G[i]) {
      if (owner[g.meas] < 0) owner[g.meas] = i;
      else parent[find(i)] = find(owner[g.meas]);
    }
  std::vector<std::vector<int>> clusters;
  {
    std::vector<int> idx(nT, -1);
    for (int i = 0; i < nT; ++i) {
      const int r = find(i);
      if (idx[r] < 0) { idx[r] = static_cast<int>(clusters.size()); clusters.emplace_back(); }
      clusters[idx[r]].push_back(i);
    }
  }

  // beta[i][0] = kayip, beta[i][j+1] = G[i][j]
  std::vector<std::vector<double>> beta(nT);
  for (int i = 0; i < nT; ++i) beta[i].assign(G[i].size() + 1, 0.0);

  for (const auto& cl : clusters) {
    double nhyp = 1.0;
    for (int i : cl) nhyp *= static_cast<double>(G[i].size() + 1);
    if (nhyp > cfg_.jpda_max_hypotheses) {
      // Cok buyuk kume: bagimsiz PDA'ya geri dus
      for (int i : cl) {
        double s = 1.0 - pd * pg;
        beta[i][0] = s;
        for (std::size_t j = 0; j < G[i].size(); ++j) { beta[i][j + 1] = pd * G[i][j].lik / lam; s += beta[i][j + 1]; }
        for (auto& b : beta[i]) b /= s;
      }
      continue;
    }
    // Tum olurlu ortak olaylarin numaralandirilmasi (her olcum en fazla bir ize)
    std::vector<char> taken(z.size(), 0);
    std::vector<int> choice(cl.size(), 0);
    double total = 0.0;
    std::function<void(std::size_t, double)> dfs = [&](std::size_t ci, double w) {
      if (ci == cl.size()) {
        total += w;
        for (std::size_t c = 0; c < cl.size(); ++c) beta[cl[c]][choice[c]] += w;
        return;
      }
      const int i = cl[ci];
      choice[ci] = 0;
      dfs(ci + 1, w * (1.0 - pd * pg));
      for (std::size_t j = 0; j < G[i].size(); ++j) {
        const int k = G[i][j].meas;
        if (taken[k]) continue;
        taken[k] = 1;
        choice[ci] = static_cast<int>(j) + 1;
        dfs(ci + 1, w * pd * G[i][j].lik / lam);
        taken[k] = 0;
      }
      choice[ci] = 0;
    };
    dfs(0, 1.0);
    for (int i : cl)
      for (auto& b : beta[i]) b /= std::max(total, 1e-300);
  }

  for (int i = 0; i < nT; ++i) {
    auto& tr = tracks_[i];
    if (G[i].empty()) { tr.filter.missed(); continue; }
    std::vector<Measurement> zs;
    for (const auto& g : G[i]) { zs.push_back(z[g.meas]); used[g.meas] = 1; }
    tr.filter.updatePDA(zs, beta[i], pd, pg, lam);
    tr.updated_this_scan = (1.0 - beta[i][0]) > 0.5;
  }
}

void Tracker::manage(const std::vector<Measurement>& z, const std::vector<char>& used, double t) {
  // 1) Iz durum makinesi
  for (std::size_t i = 0; i < tracks_.size(); ++i) {
    auto& tr = tracks_[i];
    const bool blind = std::abs(pred_[i].zhat(2)) < cfg_.blind_speed;
    if (!tr.updated_this_scan && blind && tr.status == TrackStatus::Confirmed &&
        tr.blind_coast < cfg_.max_blind_coast) {
      ++tr.blind_coast;  // beklenen kayip: sayaclari degistirme
      continue;
    }
    tr.blind_coast = 0;
    tr.hits.push_back(tr.updated_this_scan);
    if (static_cast<int>(tr.hits.size()) > cfg_.confirm_n) tr.hits.pop_front();
    tr.consecutive_misses = tr.updated_this_scan ? 0 : tr.consecutive_misses + 1;
    const int nh = static_cast<int>(std::count(tr.hits.begin(), tr.hits.end(), true));
    if (tr.status == TrackStatus::Tentative && nh >= cfg_.confirm_m) tr.status = TrackStatus::Confirmed;
  }
  auto dead = [&](const Track& tr) {
    const Vec4 x = tr.filter.x();
    const Mat4 P = tr.filter.P();
    const double r = std::hypot(x(0), x(2));
    if (r > cfg_.max_range || std::abs(std::atan2(x(0), x(2))) > cfg_.max_abs_azimuth) return true;
    if (std::sqrt(P(0, 0) + P(2, 2)) > 1500.0) return true;
    if (tr.status == TrackStatus::Tentative) {
      const int nh = static_cast<int>(std::count(tr.hits.begin(), tr.hits.end(), true));
      if (tr.consecutive_misses >= cfg_.max_misses_tentative) return true;
      if (static_cast<int>(tr.hits.size()) == cfg_.confirm_n && nh < cfg_.confirm_m) return true;
      return false;
    }
    return tr.consecutive_misses >= cfg_.max_misses_confirmed;
  };
  tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), dead), tracks_.end());

  // 2) Cift izleri birlestir: dogrulanmis bir ize cok yakin izlerden genc olani sil
  std::vector<char> kill(tracks_.size(), 0);
  for (std::size_t a = 0; a < tracks_.size(); ++a)
    for (std::size_t b = a + 1; b < tracks_.size(); ++b) {
      if (kill[a] || kill[b]) continue;
      const Vec4 xa = tracks_[a].filter.x(), xb = tracks_[b].filter.x();
      const double dp = std::hypot(xa(0) - xb(0), xa(2) - xb(2));
      const double dv = std::hypot(xa(1) - xb(1), xa(3) - xb(3));
      if (dp < 40.0 && dv < 15.0) {
        const bool a_conf = tracks_[a].status == TrackStatus::Confirmed;
        const bool b_conf = tracks_[b].status == TrackStatus::Confirmed;
        if (a_conf && !b_conf) kill[b] = 1;
        else if (b_conf && !a_conf) kill[a] = 1;
        else kill[tracks_[a].id > tracks_[b].id ? a : b] = 1;
      }
    }
  std::vector<Track> keep;
  for (std::size_t i = 0; i < tracks_.size(); ++i)
    if (!kill[i]) keep.push_back(std::move(tracks_[i]));
  tracks_ = std::move(keep);

  // 3) Kullanilmayan olcumlerden yeni gecici izler (dogrulanmis izlerin kapisinda degilse)
  for (std::size_t k = 0; k < z.size(); ++k) {
    if (used[k]) continue;
    bool in_conf_gate = false;
    for (const auto& tr : tracks_) {
      if (tr.status != TrackStatus::Confirmed || tr.age == 0) continue;
      const auto pm = tr.filter.predictedMeasurement();
      const Mat3 S = pm.HPHt + z[k].R;
      const Vec3 nu = innovation(z[k].z, pm.zhat);
      if (nu.dot(S.ldlt().solve(nu)) < gamma_) { in_conf_gate = true; break; }
    }
    if (in_conf_gate) continue;
    Track tr;
    tr.id = next_id_++;
    Vec4 x;
    Mat4 P;
    initFromMeasurement(z[k], cfg_.init_sigma_tangential, x, P);
    tr.filter = makeFilter(x, P);
    tr.hits.push_back(true);
    tr.t_birth = t;
    tracks_.push_back(std::move(tr));
  }
}

}  // namespace radar::trk
