#ifndef ONNX_CLASSIFIER_PREDICTOR_HPP
#define ONNX_CLASSIFIER_PREDICTOR_HPP

#include "feature_batch.hpp"

#include <array>
#include <memory>
#include <mutex>

namespace onnx_classifier {

/// @brief 1件分のカテゴリ別スコアと対応するラベル
struct Prediction {
    std::array<float, 2> scores;  ///< 出力列順のスコア
    std::size_t index;  ///< 最大スコアの列番号
    std::string label;  ///< 選択した列に対応するラベル
};

/// @brief 保存済みの二値分類モデルをONNX Runtimeで実行する
class Predictor {
public:
    /// @brief モデルを読み込まずに推論器を作成する
    Predictor();

    /**
     * @brief 保存済みモデルを読み込んで入出力仕様をメタデータと照合する
     * @param onnx_path ONNXモデルのパス
     * @param json_path モデルに対応するJSONメタデータのパス
     * @throws std::invalid_argument モデルとメタデータが一致しない場合
     * @throws std::runtime_error ファイルの読み込みまたはONNX Runtimeでのモデルのロードに失敗した場合
     */
    Predictor(const std::string& onnx_path, const std::string& json_path);

    Predictor(const Predictor&) = delete;
    Predictor& operator=(const Predictor&) = delete;

    /**
     * @brief 保存済みモデルとJSONを検証して使用するモデルを切り替える
     * @param onnx_path ONNX Runtimeが対応する自己完結型ONNXモデルのパス
     * @param json_path 対応するJSONメタデータのパス
     * @details 検証に成功した場合にモデルを切り替える。処理中の推論は
     *          開始時に選択したモデルを使い続ける。
     * @throws std::invalid_argument モデルとメタデータが一致しない場合
     * @throws std::runtime_error ファイルの読み込みまたはONNX Runtimeでのモデルのロードに失敗した場合
     */
    void LoadModel(const std::string& onnx_path, const std::string& json_path);

    /// @brief ONNX Runtimeのセッションを解放する
    ~Predictor();

    /**
     * @brief 1件分の入力から2カテゴリのスコアと最大値に対応するラベルを返す
     * @param inputs JSONの形状とONNXの型に従う1件分の入力
     * @return 出力列順のスコアと選択した列番号およびラベル
     * @throws std::logic_error モデルが未設定の場合
     * @throws std::invalid_argument 入力の型や形状が一致しない場合
     */
    Prediction PredictScores(const Inputs& inputs) const;

    /**
     * @brief 読み込んだモデルでバッチのラベルを予測する
     * @param inputs 現在のモデルのメタデータに合う名前付き特徴量グループ
     * @return 入力行順に並んだ二値ラベル。各サンプルにつき1つ返す。
     * @throws std::logic_error モデルが読み込まれていない場合
     * @throws std::invalid_argument 入力グループがメタデータの仕様と一致しない場合
     * @throws std::runtime_error モデルが不正なスコアテンソルを返した場合
     */
    std::vector<int> Predict(const Inputs& inputs) const;

private:
    struct Impl;

    /// @brief 推論中にモデルが切り替わっても使い続けられるように現在のモデルを取得する
    /// @return 現在のモデルを指す共有ポインタ（未設定時は空の共有ポインタ）
    std::shared_ptr<Impl> GetModel() const;

    /// @brief 指定行の特徴量をモデルに渡してスコアとカテゴリを取得する
    /// @param model 呼び出し開始時のモデル
    /// @param inputs 全入力グループ
    /// @param row 推論対象の行番号
    /// @return 指定した1件分の推論結果
    static Prediction RunSample(Impl& model, const Inputs& inputs, std::size_t row);
    mutable std::mutex model_mutex_;  ///< モデルの取得と交換を排他制御するミューテックス
    std::shared_ptr<Impl> model_;  ///< 推論開始時に共有する現在のモデル
};

}  // namespace onnx_classifier

#endif
