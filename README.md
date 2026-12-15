# C++11 ONNX 二値分類

`onnx_classifier::Trainer::Train` は、ラベル `0` と `1` を使って非線形の RBF カーネル SVM を学習します。名前付きの特徴量グループを結合し、中心化と PCA を行ってから SVM に渡します。中心化、PCA 射影、RBF カーネルの計算、二値判定を一つの ONNX グラフに保存します。エクスポート形式は、既定の ONNX Runtime 1.15.0 で読める IR 8、標準 opset 12 です。

`onnx_classifier::Predictor(onnx_path, json_path)` は、保存済みのペアを読み込みます。初期化時に、実行中の ONNX Runtime でモデルをロードできるかと、入出力テンソルの名前・型・形状が JSON の仕様に合うかを確認します。非対応形式や演算子などでロードできない場合は、ONNX Runtime のエラーを含む例外を返します。`Predict(inputs)` は入力行順の `0` / `1` を返します。

JSON には入出力仕様、PCA 成分数、SVM のカーネル・C・ガンマ・収束許容値、学習サンプル数が入ります。ONNX スキーマ、IR、opset のバージョンは出力時の情報として記録します。`TrainingOptions::svm_gamma` に正の値を指定できます。既定値の `0` では `1 / PCA 成分数` が使われます。

## 実行中にモデルを切り替える

```cpp
#include "predictor.hpp"

onnx_classifier::Predictor predictor;
predictor.LoadModel("first.onnx", "first.json");
const auto first_labels = predictor.Predict(first_inputs);

predictor.LoadModel("another.onnx", "another.json");
const auto other_labels = predictor.Predict(other_inputs);
```

`LoadModel` は新しいファイルの組を開き、モデルとメタデータの整合を確認してから有効にします。読み込みや検証に失敗すると例外を返し、現在のモデルで引き続き推論できます。切り替え前に開始した推論は、その呼び出しの開始時に取得したモデルを使います。モデルごとに入力仕様が異なる場合は、切り替え後のJSONに合わせて入力を渡します。

## 推論用JSONとテンソルの形式

外部で作成した自己完結型のONNXモデルも、以下のJSONで読み込めます。

```json
{
  "inference_data": {
    "input_data": [
      {"name": "DATA_1", "shape": [10, 2]},
      {"name": "DATA_2", "shape": [20, 1]}
    ],
    "output_data": {"name": "output", "labels": ["TRUE", "FALSE"]}
  }
}
```

入力名と出力名はONNXのテンソル名に一致させます。推論時にJSONから読み取るのは `inference_data` のみです。各入力の型はONNXから取得し、C++側と型が異なる場合は例外を返します。出力は `float32` の `[1, 2]` です。

- `uint8` 入力では、JSONの `shape` は1件分の形状です。ONNX側では先頭にバッチ次元が1つある形状も受け付けます。
- `float32` 入力では、JSONと `FeatureBatch` の形状は `[幅, 高さ]`、ONNXの入力形状は `[1, 高さ, 幅]` です。各行を左から右へ、上の行から順に並べます。値の転置や型変換は行いません。

例えば幅2・高さ3の入力 `signal` は以下のように渡します。ONNXには `[1, 3, 2]` の形状で6個の値がそのまま渡ります。

```cpp
const std::vector<std::vector<float>> rows{{1.0f, -2.5f, 3.0f, 4.0f, 0.25f, 6.0f}};
const auto result = predictor.PredictScores({
    {"signal", onnx_classifier::FeatureBatch(rows, {2, 3})}
});
```

学習用の整数ラベルはカテゴリ番号です。既定の `TrainingOptions::category_labels` は `{"TRUE", "FALSE"}` で、0列目が TRUE、1列目が FALSE です。学習したSVMの判定値を d とするとスコアは `[-d, d]` です。スコアは確率を表すものではありません。最大値の列を選び、同点の場合は0列目を選びます。

`PredictScores` は1件分のスコア、選択した列番号、対応する文字列を返します。`Predict` は複数件を入力順に処理して列番号を返します。学習では `std::uint8_t` の入力だけを受け付けます。

## ビルドとテスト

CMake 3.20 以上、C++ コンパイラ、初回構成時に依存アーカイブへアクセスできる環境が必要です。Windows x64 では、Visual Studio の「C++ によるデスクトップ開発」ワークロードを使用できます。

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

Linux x86-64 / AArch64 では同じソースをビルドできます。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CMake が各構成に必要なライブラリを取得します。ONNX スキーマと ONNX Runtime の既定はそれぞれ 1.15.0 です。構成時に `-DONNX_SCHEMA_VERSION=<版>`、`-DONNXRUNTIME_VERSION=<版>` を指定して取得先を変更できます。取得済みの Runtime は `-DONNXRUNTIME_ROOT=<展開先>` で指定できます。選んだ依存ライブラリは C++11 で利用できる必要があります。両方をビルドしたときのテスト出力は `build/onnx_classifier_Release.onnx` と `build/onnx_classifier_Release.json` です。

## サブプロジェクトを単独でビルドする

学習には `training/` と `common/`、推論には `inference/` と `common/` が必要です。各組を同じ親ディレクトリに置けば、ルートの `CMakeLists.txt` がなくてもビルドできます。`common/` には特徴量グループ、ファイル入出力、共通のビルド設定をまとめています。

| ソース | ライブラリターゲット | 公開ヘッダー | 依存ライブラリ |
| --- | --- | --- | --- |
| `training` | `onnx_classifier_training` | `trainer.hpp` | ONNX スキーマ、Protobuf、Eigen、LIBSVM、nlohmann/json |
| `inference` | `onnx_classifier_inference` | `predictor.hpp` | ONNX Runtime、nlohmann/json |

Windows x64 の学習用コマンドです。

```powershell
cmake -S training -B build-only-training -A x64
cmake --build build-only-training --config Release --target onnx_classifier_train
ctest --test-dir build-only-training -C Release --output-on-failure
```

推論用のテストは `inference/tests/fixtures/xor.onnx` と `xor.json` を読み込むため、学習を実行する必要はありません。

```powershell
cmake -S inference -B build-only-inference -A x64
cmake --build build-only-inference --config Release --target onnx_classifier_infer
ctest --test-dir build-only-inference -C Release --output-on-failure
```

Linux では `-A x64` を `-DCMAKE_BUILD_TYPE=Release` に置き換えます。学習テストで生成したモデルを推論単独の CTest に使う場合は、推論の構成時に `-DONNX_CLASSIFIER_TEST_MODEL_PREFIX="$PWD/build-only-training/onnx_classifier_Release"` を追加します。ライブラリだけが必要な場合は `-DBUILD_TESTING=OFF` を指定します。

ルートからの一括ビルドでは従来どおり `-DONNX_CLASSIFIER_BUILD_INFERENCE=OFF` で学習のみ、`-DONNX_CLASSIFIER_BUILD_TRAINING=OFF` で推論のみを選べます。

両方の機能を使う場合は、CMake の `onnx_classifier` ターゲットと `onnx_classifier.hpp` を利用できます。学習側の `OnnxExporter` が ONNX を生成し、`MetadataWriter` が JSON を出力します。推論側は `MetadataReader` で JSON を読み込み、`Predictor` で ONNX Runtime のセッションを管理します。

## 学習と推論を個別に実行する

Windows では、ルートからの一括ビルド後にリポジトリのルートから実行します。

```powershell
.\build\training\Release\onnx_classifier_train.exe model.onnx model.json
.\build\inference\Release\onnx_classifier_infer.exe model.onnx model.json
```

Linux の一括ビルド後は次のように実行します。

```sh
./build/training/onnx_classifier_train model.onnx model.json
./build/inference/onnx_classifier_infer model.onnx model.json
```

`onnx_classifier_train` は XOR 型のデータで学習し、指定した2つのファイルを出力します。`onnx_classifier_infer` はファイルを読み込み、学習に使っていない4件の期待値 `1 0 1 0` を照合します。1件ごとのスコアとラベルの対応、形状が異なる入力の拒否も検証します。一括ビルドの CTest では学習テストがファイルを作成し、推論テストが別プロセスで読み込みます。さらに、外部モデルへの切り替え、失敗時のモデル保持、元のモデルへの切り戻しを検証します。

## 入力グループ

各グループに1行1件のデータと1件分の形状を渡します。各行は行優先で平坦化し、グループ間でサンプル順をそろえます。次の例はテストで生成したモデルを使います。

```cpp
#include "predictor.hpp"

using namespace onnx_classifier;
using Rows = std::vector<std::vector<std::uint8_t>>;

Rows first(1, std::vector<std::uint8_t>(20, 128));
Rows second = first;
first[0][0] = 130;
second[0][0] = 125;
Inputs inputs = {
    {"DATA_1", FeatureBatch(first, {10, 2})},
    {"DATA_2", FeatureBatch(second, {20, 1})}
};
Predictor model("model.onnx", "model.json");
const auto result = model.PredictScores(inputs);
// result.scores[0], result.scores[1], result.index, result.label
```

学習時も同じ入力形式を使います。PCA 成分数の範囲は `1` から `min(1件あたりの全入力の合計要素数, 学習サンプル数 - 1)` までです。
