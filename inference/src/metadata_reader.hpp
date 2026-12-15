#ifndef ONNX_CLASSIFIER_METADATA_READER_HPP
#define ONNX_CLASSIFIER_METADATA_READER_HPP

#include <cstdint>
#include <string>
#include <vector>

namespace onnx_classifier {

/// @brief 1件分の形状と実行時のバッチ次元を含む形状を保持する
struct InferenceInput {
    std::string name;                        ///< 入力テンソル名
    std::vector<std::int64_t> shape;          ///< JSONに記載された1件分の形状
    bool is_float;                         ///< ONNX入力がfloat32の場合はtrue
    std::vector<std::int64_t> tensor_shape;   ///< ONNX Runtimeに渡す形状
};

/// @brief 推論に必要な入力仕様と出力カテゴリの対応
struct InferenceMetadata {
    std::vector<InferenceInput> inputs;    ///< 各入力の名前と形状
    std::string output_name;          ///< スコアを返すテンソル名
    std::vector<std::string> labels;   ///< 出力列の順に並ぶカテゴリ名
};

/// @brief 保存済みモデルのJSONメタデータを読み込んで検証する
class MetadataReader {
public:
    /// @brief JSONを読み込んで入出力仕様を検証する
    /// @param path メタデータのファイルパス
    /// @return 検証済みの推論用メタデータ
    /// @throws std::invalid_argument JSONの形式が不正な場合
    static InferenceMetadata Read(const std::string& path);
};

}  // namespace onnx_classifier

#endif
