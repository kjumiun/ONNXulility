#include "training.hpp"

#include <Eigen/SVD>
#include <svm.h>

#include <cmath>
#include <memory>
#include <stdexcept>

namespace onnx_classifier {
namespace {

using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/// @brief LIBSVMが確保したモデルとその内部領域を解放する
void DestroySvm(svm_model* model) {
    svm_free_and_destroy_model(&model);
}

}  // namespace

FittedModel Fit(const std::vector<double>& samples, std::size_t feature_count,
                const std::vector<int>& labels, const TrainingOptions& options) {
    const auto rows = static_cast<Eigen::Index>(labels.size());
    const auto columns = static_cast<Eigen::Index>(feature_count);
    const auto components = static_cast<Eigen::Index>(options.pca_components);
    const Eigen::Map<const RowMajorMatrix> data(samples.data(), rows, columns);
    const Eigen::RowVectorXd mean = data.colwise().mean();
    const Eigen::MatrixXd centered = data.rowwise() - mean;
    if (!centered.allFinite()) {
        throw std::runtime_error("Centering produced non-finite PCA inputs");
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> pca(centered, Eigen::ComputeThinV);
    if (pca.info() != Eigen::Success) {
        throw std::runtime_error("PCA singular value decomposition failed");
    }
    const RowMajorMatrix projection = pca.matrixV().leftCols(components);
    const Eigen::MatrixXd projected = centered * projection;
    if (!projected.allFinite()) {
        throw std::runtime_error("PCA projection produced non-finite values");
    }

    std::vector<double> targets(labels.begin(), labels.end());
    std::vector<svm_node> nodes(labels.size() * (options.pca_components + 1));
    std::vector<svm_node*> vectors(labels.size());
    for (Eigen::Index row = 0; row < rows; ++row) {
        svm_node* vector = nodes.data() + row * (components + 1);
        vectors[row] = vector;
        for (Eigen::Index column = 0; column < components; ++column) {
            vector[column] = svm_node{static_cast<int>(column + 1), projected(row, column)};
        }
        vector[components] = svm_node{-1, 0.0};
    }
    const svm_problem problem = {static_cast<int>(rows), targets.data(), vectors.data()};
    svm_parameter parameter = {};
    parameter.svm_type = C_SVC;
    parameter.kernel_type = RBF;
    parameter.C = options.svm_c;
    parameter.eps = options.svm_tolerance;
    parameter.gamma = options.svm_gamma == 0.0 ? 1.0 / components : options.svm_gamma;
    parameter.cache_size = 100;
    parameter.shrinking = 1;
    if (const char* error = svm_check_parameter(&problem, &parameter)) {
        throw std::invalid_argument(error);
    }
    const std::unique_ptr<svm_model, decltype(&DestroySvm)> svm(
        svm_train(&problem, &parameter), DestroySvm);
    if (!svm || svm->nr_class != 2 || svm->l <= 0) {
        throw std::runtime_error("Binary SVM training failed");
    }

    // LIBSVM scores its first class positively. Orient the exported score toward label 1.
    const double sign = svm->label[0] == 1 ? 1.0 : -1.0;
    FittedModel model;
    model.mean.assign(mean.data(), mean.data() + mean.size());
    model.components.assign(projection.data(), projection.data() + projection.size());
    model.gamma = parameter.gamma;
    model.support_vectors.assign(static_cast<std::size_t>(svm->l) * options.pca_components, 0.0);
    model.coefficients.reserve(svm->l);
    for (int i = 0; i < svm->l; ++i) {
        for (const svm_node* node = svm->SV[i]; node->index != -1; ++node) {
            const auto offset = static_cast<std::size_t>(i) * options.pca_components;
            model.support_vectors[offset + node->index - 1] = node->value;
        }
        const double coefficient = sign * svm->sv_coef[0][i];
        if (!std::isfinite(coefficient)) {
            throw std::runtime_error("SVM produced a non-finite coefficient");
        }
        model.coefficients.push_back(coefficient);
    }
    model.intercept = -sign * svm->rho[0];
    if (!std::isfinite(model.intercept)) {
        throw std::runtime_error("SVM produced a non-finite intercept");
    }
    return model;
}

}  // namespace onnx_classifier
