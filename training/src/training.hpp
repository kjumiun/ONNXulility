#ifndef ONNX_CLASSIFIER_TRAINING_HPP
#define ONNX_CLASSIFIER_TRAINING_HPP

#include "trainer.hpp"

namespace onnx_classifier {

/// @brief PCAの射影と学習済みRBFカーネルSVMの係数を保持する
struct FittedModel {
    std::vector<double> mean;  ///< 中心化に使う各特徴量の平均
    std::vector<double> components;  ///< 特徴量数×主成分数の行優先射影行列
    std::vector<double> support_vectors;  ///< 主成分空間でのサポートベクトルを行優先で並べた配列
    std::vector<double> coefficients;  ///< 各サポートベクトルに対応する符号付き係数
    double gamma;  ///< RBFカーネルの係数
    double intercept;  ///< カテゴリ1を正とする判定関数の切片
};

/// @brief 行優先の特徴量行列からPCAと二値分類器を学習する
/// @param samples サンプル順に連結した全特徴量
/// @param feature_count 1件あたりの特徴量数
/// @param labels 各行のカテゴリ番号
/// @param options 学習パラメータ
/// @return ONNXへの変換に必要な学習結果
FittedModel Fit(const std::vector<double>& samples, std::size_t feature_count,
                const std::vector<int>& labels, const TrainingOptions& options);

}  // namespace onnx_classifier

#endif
