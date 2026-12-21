#include "msckf/msckf_sidecar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>

#include "common/algebra.hpp"
#include "state/state.hpp"
#include "system/fmcw_lio.hpp"

namespace fmcw_lio {
namespace {

constexpr int kImu = 18;
constexpr int kClone = 6;

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
    return SO3::skewVec(v);
}

}  // namespace

MsckfSidecar::MsckfSidecar() {
    const double pitch = 8.0 * M_PI / 180.0;
    const double c = std::cos(pitch), s = std::sin(pitch);
    Eigen::Matrix3d R_bl;
    R_bl << c, 0, s, 0, 1, 0, -s, 0, c;
    Eigen::Matrix3d R_lcv;
    R_lcv << 0, 0, 1, -1, 0, 0, 0, -1, 0;
    R_bc_ = R_bl * R_lcv;
    p_bc_ = Eigen::Vector3d(0.08, 0.0, 0.46);
}

MsckfSidecar::~MsckfSidecar() {
    if (covSink() == this) covSink() = nullptr;
}

void MsckfSidecar::setExtrinsics(const Eigen::Matrix3d& R_bc, const Eigen::Vector3d& p_bc) {
    R_bc_ = R_bc;
    p_bc_ = p_bc;
}

bool MsckfSidecar::loadTracks(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    char magic[4];
    in.read(magic, 4);
    if (!in || std::string(magic, 4) != "G1TR") return false;
    std::uint32_t nframes = 0;
    in.read(reinterpret_cast<char*>(&nframes), 4);
    frames_.clear();
    frames_.reserve(nframes);
    for (std::uint32_t i = 0; i < nframes; ++i) {
        Frame f;
        std::uint32_t n = 0;
        in.read(reinterpret_cast<char*>(&f.t), 8);
        in.read(reinterpret_cast<char*>(&n), 4);
        f.ids.resize(n);
        f.uv.resize(n);
        if (n) in.read(reinterpret_cast<char*>(f.ids.data()), static_cast<std::streamsize>(n * 4));
        for (std::uint32_t k = 0; k < n; ++k) {
            float uv[2];
            in.read(reinterpret_cast<char*>(uv), 8);
            f.uv[k] = Eigen::Vector2d(uv[0], uv[1]);
        }
        if (!in) return false;
        frames_.push_back(std::move(f));
    }
    loaded_ = !frames_.empty();
    covSink() = this;
    return loaded_;
}

double MsckfSidecar::chi2_95(int k) {
    const double kk = std::max(k, 1);
    return kk * std::pow(1.0 - 2.0 / (9.0 * kk) + 1.645 * std::sqrt(2.0 / (9.0 * kk)), 3);
}

void MsckfSidecar::onPropagate(const Eigen::MatrixXd& Fx) {
    if (Pxc_.size() == 0) return;
    Pxc_ = Fx * Pxc_;
}

void MsckfSidecar::onLeftMap(const Eigen::MatrixXd& A) {
    if (Pxc_.size() == 0) return;
    Pxc_ = A * Pxc_;
}

void MsckfSidecar::onPlaneBegin() { Pxc_prop_ = Pxc_; }

void MsckfSidecar::onPlaneIter(const Eigen::MatrixXd& J, bool final_iter,
                               const Eigen::MatrixXd& IminusKH, const Eigen::MatrixXd& L) {
    if (Pxc_prop_.size() == 0) return;
    Pxc_ = J * Pxc_prop_;
    if (final_iter) Pxc_ = L * IminusKH * Pxc_;
}

Eigen::Matrix3d MsckfSidecar::camRotation(const Clone& c) const { return c.R * R_bc_; }

Eigen::Vector3d MsckfSidecar::camPosition(const Clone& c) const { return c.p + c.R * p_bc_; }

int MsckfSidecar::cloneIndex(int uid) const {
    for (int i = 0; i < static_cast<int>(clones_.size()); ++i) {
        if (clones_[i].uid == uid) return i;
    }
    return -1;
}

void MsckfSidecar::augment(const Eigen::Matrix3d& R, const Eigen::Vector3d& p, const Eigen::MatrixXd& P) {
    Clone c;
    c.uid = next_uid_++;
    c.R = R;
    c.p = p;
    Eigen::Matrix<double, 6, 18> G = Eigen::Matrix<double, 6, 18>::Zero();
    G.block<3, 3>(0, 0).setIdentity();
    G.block<3, 3>(3, 6).setIdentity();
    const Eigen::MatrixXd Pxc_new = P * G.transpose();
    const Eigen::MatrixXd Pcc_new = G * P * G.transpose();
    const int n = static_cast<int>(clones_.size());
    Eigen::MatrixXd Pxc(kImu, kClone * (n + 1));
    Eigen::MatrixXd Pcc = Eigen::MatrixXd::Zero(kClone * (n + 1), kClone * (n + 1));
    if (n) {
        Pxc.leftCols(kClone * n) = Pxc_;
        Pcc.topLeftCorner(kClone * n, kClone * n) = Pcc_;
        const Eigen::MatrixXd cross = Pxc_.transpose() * G.transpose();
        Pcc.block(0, kClone * n, kClone * n, kClone) = cross;
        Pcc.block(kClone * n, 0, kClone, kClone * n) = cross.transpose();
    }
    Pxc.rightCols(kClone) = Pxc_new;
    Pcc.bottomRightCorner(kClone, kClone) = Pcc_new;
    Pxc_ = std::move(Pxc);
    Pcc_ = std::move(Pcc);
    clones_.push_back(c);
}

void MsckfSidecar::marginalizeOldest() {
    if (clones_.empty()) return;
    const int old = clones_.front().uid;
    clones_.erase(clones_.begin());
    const int n = static_cast<int>(clones_.size());
    if (n == 0) {
        Pxc_.resize(0, 0);
        Pcc_.resize(0, 0);
    } else {
        Pxc_ = Pxc_.rightCols(kClone * n).eval();
        Pcc_ = Pcc_.bottomRightCorner(kClone * n, kClone * n).eval();
    }
    for (auto it = tracks_.begin(); it != tracks_.end();) {
        auto& obs = it->second;
        obs.erase(std::remove_if(obs.begin(), obs.end(),
                                 [&](const auto& o) { return o.first == old; }),
                  obs.end());
        if (obs.empty()) it = tracks_.erase(it);
        else ++it;
    }
}

bool MsckfSidecar::triangulate(const std::vector<std::pair<int, Eigen::Vector2d>>& obs,
                               Eigen::Vector3d& pf) const {
    if (obs.size() < 3) return false;
    std::vector<Eigen::Matrix3d> Rc;
    std::vector<Eigen::Vector3d> pc;
    Rc.reserve(obs.size());
    pc.reserve(obs.size());
    for (const auto& o : obs) {
        const int i = cloneIndex(o.first);
        if (i < 0) return false;
        Rc.push_back(camRotation(clones_[i]));
        pc.push_back(camPosition(clones_[i]));
    }
    const double baseline = [&]() {
        double m = 0.0;
        for (const auto& p : pc) m = std::max(m, (p - pc.front()).norm());
        return m;
    }();
    if (baseline < 0.03) return false;

    Eigen::MatrixXd A(3 * static_cast<int>(obs.size()), 3);
    Eigen::VectorXd b(3 * static_cast<int>(obs.size()));
    for (int j = 0; j < static_cast<int>(obs.size()); ++j) {
        Eigen::Vector3d ray(obs[j].second.x(), obs[j].second.y(), 1.0);
        const Eigen::Matrix3d M = skew(ray.normalized()) * Rc[j].transpose();
        A.block(3 * j, 0, 3, 3) = M;
        b.segment<3>(3 * j) = M * pc[j];
    }
    const Eigen::Matrix3d N = A.transpose() * A;
    if (N.jacobiSvd().singularValues()(2) < 1e-9) return false;
    pf = N.ldlt().solve(A.transpose() * b);

    double lam = 1e-3;
    for (int it = 0; it < 8; ++it) {
        Eigen::VectorXd r(2 * static_cast<int>(obs.size()));
        Eigen::MatrixXd J(2 * static_cast<int>(obs.size()), 3);
        bool bad = false;
        for (int j = 0; j < static_cast<int>(obs.size()); ++j) {
            const Eigen::Vector3d q = Rc[j].transpose() * (pf - pc[j]);
            if (q.z() < 1e-3) { bad = true; break; }
            r(2 * j) = q.x() / q.z() - obs[j].second.x();
            r(2 * j + 1) = q.y() / q.z() - obs[j].second.y();
            Eigen::Matrix<double, 2, 3> Jp;
            Jp << 1.0 / q.z(), 0, -q.x() / (q.z() * q.z()),
                  0, 1.0 / q.z(), -q.y() / (q.z() * q.z());
            J.block(2 * j, 0, 2, 3) = Jp * Rc[j].transpose();
        }
        if (bad) return false;
        const Eigen::Matrix3d H = J.transpose() * J;
        const Eigen::Vector3d step = (H + lam * (H.diagonal().asDiagonal().toDenseMatrix() + 1e-9 * Eigen::Matrix3d::Identity())).ldlt().solve(-J.transpose() * r);
        const Eigen::Vector3d pf_new = pf + step;
        Eigen::VectorXd r_new(r.size());
        bool bad_new = false;
        double cost_new = 0.0;
        for (int j = 0; j < static_cast<int>(obs.size()); ++j) {
            const Eigen::Vector3d q = Rc[j].transpose() * (pf_new - pc[j]);
            if (q.z() < 1e-3) { bad_new = true; break; }
            r_new(2 * j) = q.x() / q.z() - obs[j].second.x();
            r_new(2 * j + 1) = q.y() / q.z() - obs[j].second.y();
        }
        if (!bad_new) cost_new = r_new.squaredNorm();
        if (!bad_new && cost_new < r.squaredNorm()) {
            pf = pf_new;
            lam *= 0.3;
            if (step.norm() < 1e-6) break;
        } else {
            lam *= 10.0;
        }
    }

    double rms = 0.0;
    for (int j = 0; j < static_cast<int>(obs.size()); ++j) {
        const Eigen::Vector3d q = Rc[j].transpose() * (pf - pc[j]);
        if (q.z() < 0.3 || q.z() > 40.0) return false;
        const double du = (q.x() / q.z() - obs[j].second.x()) * fx_;
        const double dv = (q.y() / q.z() - obs[j].second.y()) * fy_;
        rms += du * du + dv * dv;
    }
    rms = std::sqrt(rms / static_cast<double>(obs.size()));
    return rms <= 4.0;
}

void MsckfSidecar::updateFeatures(const std::vector<int>& tids, FMCWLIO& sys) {
    const int nclone = static_cast<int>(clones_.size());
    if (nclone == 0) return;
    const int dim = kImu + kClone * nclone;
    std::vector<Eigen::MatrixXd> rows_H;
    std::vector<Eigen::VectorXd> rows_r;
    const double sig = px_sigma_ / fx_;

    for (int tid : tids) {
        auto it = tracks_.find(tid);
        if (it == tracks_.end()) continue;
        const auto& pix = it->second;
        if (static_cast<int>(pix.size()) < 3) continue;
        std::vector<std::pair<int, Eigen::Vector2d>> obs;
        obs.reserve(pix.size());
        for (const auto& o : pix) {
            obs.emplace_back(o.first, Eigen::Vector2d((o.second.x() - cx_) / fx_, (o.second.y() - cy_) / fy_));
        }
        Eigen::Vector3d pf;
        if (!triangulate(obs, pf)) continue;

        const int m = static_cast<int>(obs.size());
        Eigen::VectorXd r(2 * m);
        Eigen::MatrixXd Hx = Eigen::MatrixXd::Zero(2 * m, dim);
        Eigen::MatrixXd Hf = Eigen::MatrixXd::Zero(2 * m, 3);
        bool bad = false;
        for (int j = 0; j < m; ++j) {
            const int i = cloneIndex(obs[j].first);
            if (i < 0) { bad = true; break; }
            const Clone& cl = clones_[i];
            const Eigen::Matrix3d Rc = camRotation(cl);
            const Eigen::Vector3d pc = camPosition(cl);
            const Eigen::Vector3d q = Rc.transpose() * (pf - pc);
            if (q.z() < 1e-3) { bad = true; break; }
            r(2 * j) = obs[j].second.x() - q.x() / q.z();
            r(2 * j + 1) = obs[j].second.y() - q.y() / q.z();
            const Eigen::Vector3d pB = cl.R.transpose() * (pf - cl.p);
            const Eigen::Vector3d qc = R_bc_.transpose() * (pB - p_bc_);
            Eigen::Matrix<double, 2, 3> Jp;
            Jp << 1.0 / qc.z(), 0, -qc.x() / (qc.z() * qc.z()),
                  0, 1.0 / qc.z(), -qc.y() / (qc.z() * qc.z());
            Jp = Jp * R_bc_.transpose();
            const int s = kImu + kClone * i;
            Hx.block(2 * j, s, 2, 3) = Jp * skew(pB);
            Hx.block(2 * j, s + 3, 2, 3) = -Jp * cl.R.transpose();
            Hf.block(2 * j, 0, 2, 3) = Jp * cl.R.transpose();
        }
        if (bad) continue;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(Hf, Eigen::ComputeFullU);
        const Eigen::MatrixXd Nn = svd.matrixU().rightCols(2 * m - 3);
        const Eigen::VectorXd ro = Nn.transpose() * r;
        const Eigen::MatrixXd Ho = Nn.transpose() * Hx;
        Eigen::MatrixXd P = Eigen::MatrixXd::Zero(dim, dim);
        P.topLeftCorner(kImu, kImu) = sys.getCovariance();
        P.topRightCorner(kImu, kClone * nclone) = Pxc_;
        P.bottomLeftCorner(kClone * nclone, kImu) = Pxc_.transpose();
        P.bottomRightCorner(kClone * nclone, kClone * nclone) = Pcc_;
        const Eigen::MatrixXd S = Ho * P * Ho.transpose() + Eigen::MatrixXd::Identity(ro.size(), ro.size()) * sig * sig;
        const double chi = ro.dot(S.ldlt().solve(ro));
        if (!std::isfinite(chi) || chi > chi2_95(static_cast<int>(ro.size()))) continue;
        rows_H.push_back(Ho);
        rows_r.push_back(ro);
        ++features_used_;
    }
    if (rows_H.empty()) return;

    int rows = 0;
    for (const auto& H : rows_H) rows += static_cast<int>(H.rows());
    Eigen::MatrixXd H(rows, dim);
    Eigen::VectorXd r(rows);
    int at = 0;
    for (std::size_t i = 0; i < rows_H.size(); ++i) {
        H.block(at, 0, rows_H[i].rows(), dim) = rows_H[i];
        r.segment(at, rows_r[i].size()) = rows_r[i];
        at += static_cast<int>(rows_H[i].rows());
    }
    if (H.rows() > H.cols()) {
        Eigen::HouseholderQR<Eigen::MatrixXd> qr(H);
        const Eigen::VectorXd qt_r = qr.householderQ().transpose() * r;
        H = qr.matrixQR().topRows(dim).triangularView<Eigen::Upper>();
        r = qt_r.head(dim);
    }

    Eigen::MatrixXd P = Eigen::MatrixXd::Zero(dim, dim);
    P.topLeftCorner(kImu, kImu) = sys.getCovariance();
    P.topRightCorner(kImu, kClone * nclone) = Pxc_;
    P.bottomLeftCorner(kClone * nclone, kImu) = Pxc_.transpose();
    P.bottomRightCorner(kClone * nclone, kClone * nclone) = Pcc_;
    const Eigen::MatrixXd Rm = Eigen::MatrixXd::Identity(H.rows(), H.rows()) * sig * sig;
    const Eigen::MatrixXd S = H * P * H.transpose() + Rm;
    const Eigen::MatrixXd K = S.ldlt().solve(H * P).transpose();
    const Eigen::VectorXd dx = K * r;
    const Eigen::MatrixXd IKH = Eigen::MatrixXd::Identity(dim, dim) - K * H;
    P = IKH * P * IKH.transpose() + K * Rm * K.transpose();
    P = 0.5 * (P + P.transpose());

    Eigen::MatrixXd G = Eigen::MatrixXd::Identity(dim, dim);
    G.block<3, 3>(0, 0) = SO3::Jl(dx.segment<3>(0)).transpose();
    for (int i = 0; i < nclone; ++i) {
        const int s = kImu + kClone * i;
        G.block<3, 3>(s, s) = SO3::Jl(dx.segment<3>(s)).transpose();
        clones_[i].R = clones_[i].R * SO3::Exp(dx.segment<3>(s)).getMat();
        clones_[i].p += dx.segment<3>(s + 3);
    }
    P = G * P * G.transpose();
    P = 0.5 * (P + P.transpose());

    sys.applyErrorState(dx.head(kImu));
    sys.setFilterCovariance(P.topLeftCorner(kImu, kImu));
    Pxc_ = P.topRightCorner(kImu, kClone * nclone);
    Pcc_ = P.bottomRightCorner(kClone * nclone, kClone * nclone);
}

void MsckfSidecar::processScan(FMCWLIO& sys, bool slip) {
    if (!loaded_ || !sys.isInitialized()) return;
    const double t = sys.getState()->getTime();
    while (next_frame_ < frames_.size() && frames_[next_frame_].t < t - 0.06) ++next_frame_;
    if (next_frame_ >= frames_.size()) return;
    if (std::abs(frames_[next_frame_].t - t) > 0.06) return;
    const Frame& fr = frames_[next_frame_++];

    augment(sys.getState()->getRotation(), sys.getState()->getPosition(), sys.getCovariance());
    const int uid = clones_.back().uid;
    std::unordered_map<int, char> seen;
    for (std::size_t i = 0; i < fr.ids.size(); ++i) {
        tracks_[fr.ids[i]].emplace_back(uid, fr.uv[i]);
        seen[fr.ids[i]] = 1;
    }
    ++frames_used_;

    std::vector<int> ready;
    for (const auto& kv : tracks_) {
        if (!seen.count(kv.first)) ready.push_back(kv.first);
    }
    const bool marg = static_cast<int>(clones_.size()) > window_;
    if (marg) {
        const int old = clones_.front().uid;
        for (const auto& kv : tracks_) {
            if (seen.count(kv.first) && !kv.second.empty() && kv.second.front().first == old) {
                ready.push_back(kv.first);
            }
        }
    }
    if (!slip) updateFeatures(ready, sys);
    for (int tid : ready) tracks_.erase(tid);
    if (marg) marginalizeOldest();
}

}  // namespace fmcw_lio
