#pragma once

#include <Eigen/Dense>

// Optional sink for the linear maps that FMCW-LIO applies to its covariance.
// The MSCKF side-car uses these maps to keep clone cross-covariance consistent
// with IMU propagation, Doppler / leg velocity updates and the iterated plane update.
namespace fmcw_lio {

struct CovSink {
    virtual ~CovSink() = default;
    virtual void onPropagate(const Eigen::MatrixXd& Fx) = 0;
    virtual void onLeftMap(const Eigen::MatrixXd& A) = 0;
    virtual void onPlaneBegin() = 0;
    virtual void onPlaneIter(const Eigen::MatrixXd& J, bool final_iter,
                             const Eigen::MatrixXd& IminusKH, const Eigen::MatrixXd& L) = 0;
};

inline CovSink*& covSink() {
    static CovSink* sink = nullptr;
    return sink;
}

}  // namespace fmcw_lio
