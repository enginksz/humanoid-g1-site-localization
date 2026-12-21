#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>

#include "estimator/cov_hook.hpp"

namespace fmcw_lio {

class FMCWLIO;

// MSCKF window attached to the FMCW-LIO iterated ESKF.
// Clones share the filter covariance. After each scan the visual update
// writes the IMU correction back into the same state before the pose is published.
class MsckfSidecar : public CovSink {
public:
    MsckfSidecar();
    ~MsckfSidecar() override;

    bool loadTracks(const std::string& path);
    void setExtrinsics(const Eigen::Matrix3d& R_bc, const Eigen::Vector3d& p_bc);
    void processScan(FMCWLIO& sys, bool slip);

    void onPropagate(const Eigen::MatrixXd& Fx) override;
    void onLeftMap(const Eigen::MatrixXd& A) override;
    void onPlaneBegin() override;
    void onPlaneIter(const Eigen::MatrixXd& J, bool final_iter,
                     const Eigen::MatrixXd& IminusKH, const Eigen::MatrixXd& L) override;

    int framesUsed() const { return frames_used_; }
    int featuresUsed() const { return features_used_; }

private:
    struct Frame {
        double t{0.0};
        std::vector<int> ids;
        std::vector<Eigen::Vector2d> uv;  // pixels
    };
    struct Clone {
        int uid{0};
        Eigen::Matrix3d R{Eigen::Matrix3d::Identity()};
        Eigen::Vector3d p{Eigen::Vector3d::Zero()};
    };

    void augment(const Eigen::Matrix3d& R, const Eigen::Vector3d& p, const Eigen::MatrixXd& P);
    void updateFeatures(const std::vector<int>& tids, FMCWLIO& sys);
    bool triangulate(const std::vector<std::pair<int, Eigen::Vector2d>>& obs, Eigen::Vector3d& pf) const;
    void marginalizeOldest();
    Eigen::Matrix3d camRotation(const Clone& c) const;
    Eigen::Vector3d camPosition(const Clone& c) const;
    int cloneIndex(int uid) const;
    static double chi2_95(int k);

    std::vector<Frame> frames_;
    std::size_t next_frame_{0};
    std::vector<Clone> clones_;
    std::unordered_map<int, std::vector<std::pair<int, Eigen::Vector2d>>> tracks_;
    Eigen::MatrixXd Pxc_;       // 18 x 6N, IMU-clone cross covariance
    Eigen::MatrixXd Pcc_;       // 6N x 6N
    Eigen::MatrixXd Pxc_prop_;
    Eigen::Matrix3d R_bc_{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d p_bc_{Eigen::Vector3d::Zero()};
    int next_uid_{0};
    int window_{11};
    double fx_{400.0}, fy_{400.0}, cx_{320.0}, cy_{240.0};
    double px_sigma_{1.0};
    int frames_used_{0};
    int features_used_{0};
    bool loaded_{false};
};

}  // namespace fmcw_lio
