#ifndef ONNX_CLASSIFIER_TRAINER_HPP
#define ONNX_CLASSIFIER_TRAINER_HPP

#include "feature_batch.hpp"

namespace onnx_classifier {

/// @brief PCAとRBFカーネルSVMの学習パラメータ
struct TrainingOptions {
    std::vector<std::string> category_labels{"TRUE", "FALSE"};  ///< カテゴリ番号順のラベル
    std::size_t pca_components = 1;  ///< 保持する主成分数
    double svm_c = 1.0;              ///< SVMの正則化パラメータ。正の値を指定する。
    double svm_tolerance = 1e-3;     ///< LIBSVMの収束判定の許容値。正の値を指定する。
    double svm_gamma = 0.0;         ///< RBFの係数。0の場合は 1 / pca_components を使う。
};

/// @brief PCAとRBFカーネルSVMで二値分類モデルを学習・出力する
class Trainer {
public:
    /**
     * @brief PCAとSVMを学習してモデルと対応するメタデータを保存する
     * @param inputs 学習に使う名前付きfloat32特徴量グループ
     * @param labels 各サンプルのカテゴリ番号。0と1を両方含める。
     * @param options PCAとSVMの学習パラメータ
     * @param onnx_path 学習済みONNXモデルの出力パス
     * @param json_path モデルに対応するJSONメタデータの出力パス
     * @throws std::invalid_argument 入力やラベルや学習パラメータが不正な場合
     * @throws std::runtime_error 学習やシリアライズやファイル書き込みに失敗した場合
     */
    static void Train(const Inputs& inputs, const std::vector<int>& labels,
                      const TrainingOptions& options, const std::string& onnx_path,
                      const std::string& json_path);
};

}  // namespace onnx_classifier

#endif
