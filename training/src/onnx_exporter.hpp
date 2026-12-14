#ifndef ONNX_CLASSIFIER_ONNX_EXPORTER_HPP
#define ONNX_CLASSIFIER_ONNX_EXPORTER_HPP

#include "model_schema.hpp"
#include "training.hpp"

namespace onnx_classifier {

/// @brief ONNXのバイト列とメタデータ用の形式情報を保持する
struct ExportedOnnx {
    std::string bytes;  ///< シリアライズ済みのONNXモデル
    ModelInfo info;  ///< モデルの出力形式を示すバージョン情報
};

/// @brief 学習済み分類器をONNXグラフに変換する
class OnnxExporter {
public:
    /// @brief 学習結果から推論グラフを構築してシリアライズする
    /// @param specs 学習時の結合順に並んだ入力仕様
    /// @param model PCAとSVMの学習結果
    /// @return シリアライズしたONNXと形式情報
    static ExportedOnnx Serialize(const std::vector<InputSpec>& specs, const FittedModel& model);
};

}  // namespace onnx_classifier

#endif
