#ifndef ONNX_CLASSIFIER_METADATA_WRITER_HPP
#define ONNX_CLASSIFIER_METADATA_WRITER_HPP

#include "model_schema.hpp"

namespace onnx_classifier {

struct TrainingOptions;

/// @brief 学習情報とテンソル仕様をJSONに変換して保存する
class MetadataWriter {
public:
    /// @brief 入力仕様と学習結果から保存用JSONを構築する
    /// @param specs 各特徴量グループの名前と形状
    /// @param options 学習時の設定
    /// @param gamma 学習で実際に使用したRBF係数
    /// @param sample_count 学習サンプル数
    /// @param model 出力モデルのバージョン情報
    MetadataWriter(const std::vector<InputSpec>& specs, const TrainingOptions& options,
                   double gamma, std::size_t sample_count, const ModelInfo& model);
    /// @brief 構築済みのJSONを指定先に書き込む
    /// @param path 出力ファイルのパス
    void Write(const std::string& path) const;

private:
    std::string json_;  ///< 保存用のJSON文字列
};

}  // namespace onnx_classifier

#endif
