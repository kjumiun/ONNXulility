#ifndef ONNX_CLASSIFIER_MODEL_SCHEMA_HPP
#define ONNX_CLASSIFIER_MODEL_SCHEMA_HPP

#include "feature_batch.hpp"

namespace onnx_classifier {

/// @brief 学習済みモデルに設定する出力テンソル名
constexpr const char* score_output_name = "output";

/// @brief 学習と推論で共有する入力テンソルの仕様
struct InputSpec {
    std::string name;                       ///< ONNXとJSONで共通の入力名
    std::vector<std::int64_t> shape;         ///< 1件分の形状
};

/// @brief モデルの出力形式を示すバージョン情報
struct ModelInfo {
    std::string onnx_version;  ///< 出力時のONNXスキーマのバージョン
    std::int64_t ir_version;   ///< ONNX中間表現のバージョン
    std::int64_t opset_version; ///< 使用する演算子セットのバージョン
};

}  // namespace onnx_classifier

#endif
