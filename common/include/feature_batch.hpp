#ifndef ONNX_CLASSIFIER_FEATURE_BATCH_HPP
#define ONNX_CLASSIFIER_FEATURE_BATCH_HPP

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace onnx_classifier {

/// @brief 同じ形状のサンプルを行単位で保持する特徴量グループ
class FeatureBatch {
public:
    /// @brief 1件分の形状と行優先で平坦化したサンプル群から入力を作成する
    /// @param rows 1行を1件とする符号なし8ビット整数の配列
    /// @param shape 1件分の各次元の長さ。省略時は1次元とする。
    explicit FeatureBatch(const std::vector<std::vector<std::uint8_t>>& rows,
                          const std::vector<std::int64_t>& shape = {});

    /// @brief 従来の整数の初期化リストをuint8入力として扱う
    /// @param rows 1行を1件とする符号なし8ビット整数の配列
    /// @param shape 1件分の各次元の長さ
    explicit FeatureBatch(std::initializer_list<std::vector<std::uint8_t>> rows,
                          const std::vector<std::int64_t>& shape)
        : FeatureBatch(std::vector<std::vector<std::uint8_t>>(rows), shape) {}

    /// @brief float32モデル用のサンプル群を行優先で格納する
    /// @param rows 1行を1件とする浮動小数点数の配列
    /// @param shape JSONに記載された幅と高さ
    explicit FeatureBatch(const std::vector<std::vector<float>>& rows,
                          const std::vector<std::int64_t>& shape);

    /// @brief float32入力であればtrueを返す
    bool IsFloat() const { return !float_data_.empty(); }

    /// @brief 1件分のテンソル形状を返す
    const std::vector<std::int64_t>& Shape() const { return shape_; }

    /// @brief サンプル数を返す
    std::size_t Rows() const { return rows_; }
    /// @brief 1サンプルあたりの特徴量数を返す
    std::size_t Columns() const { return columns_; }

private:
    friend class Trainer;
    friend class Predictor;

    /// @brief サンプルの形状を検証して行優先で格納する
    /// @param rows 1行を1件とするサンプル群
    /// @param[out] data 型に対応する格納先
    template <typename T>
    void Store(const std::vector<std::vector<T>>& rows, std::vector<T>& data);

    std::size_t rows_;                 ///< サンプル数
    std::size_t columns_;              ///< 1件あたりの要素数
    std::vector<std::int64_t> shape_;  ///< 1件分の形状
    std::vector<std::uint8_t> data_;   ///< 行優先のuint8入力
    std::vector<float> float_data_;  ///< 行優先のfloat32入力
};

/// @brief 同じサンプルを同じ行順で保持する名前付き特徴量グループの集合
using Inputs = std::map<std::string, FeatureBatch>;

}  // namespace onnx_classifier

#endif
