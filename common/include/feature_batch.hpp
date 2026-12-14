#ifndef ONNX_CLASSIFIER_FEATURE_BATCH_HPP
#define ONNX_CLASSIFIER_FEATURE_BATCH_HPP

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace onnx_classifier {

/// @brief 同じ形状のuint8サンプルを行単位で保持する特徴量グループ
class FeatureBatch {
public:
    /// @brief 1件分の形状と行優先で平坦化したサンプル群から入力を作成する
    /// @param rows 1行を1件とする符号なし8ビット整数の配列
    /// @param shape 1件分の各次元の長さ。省略時は1次元とする。
    explicit FeatureBatch(const std::vector<std::vector<std::uint8_t>>& rows,
                          const std::vector<std::int64_t>& shape = {});

    /// @brief 1件分のテンソル形状を返す
    const std::vector<std::int64_t>& Shape() const { return shape_; }

    /// @brief サンプル数を返す
    std::size_t Rows() const { return rows_; }
    /// @brief 1サンプルあたりの特徴量数を返す
    std::size_t Columns() const { return columns_; }

private:
    friend class Trainer;
    friend class Predictor;

    std::size_t rows_;                 ///< サンプル数
    std::size_t columns_;              ///< 1件あたりの要素数
    std::vector<std::int64_t> shape_;  ///< 1件分の形状
    std::vector<std::uint8_t> data_;   ///< 行優先で格納した全サンプルの値
};

/// @brief 同じサンプルを同じ行順で保持する名前付き特徴量グループの集合
using Inputs = std::map<std::string, FeatureBatch>;

}  // namespace onnx_classifier

#endif
