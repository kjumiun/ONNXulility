#include "predictor.hpp"

#include "file_io.hpp"
#include "metadata_reader.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace onnx_classifier {
namespace {

/// @brief ONNXの動的次元を許容して実行時の形状と照合する
/// @param actual モデルが宣言する形状
/// @param expected 推論で使用する形状
/// @return 次元数と固定次元の長さが一致すればtrue
bool CompatibleShape(const std::vector<std::int64_t>& actual, const std::vector<std::int64_t>& expected) {
    if (actual.size() != expected.size()) {
        return false;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] >= 0 && actual[i] != expected[i]) {
            return false;
        }
    }
    return true;
}

/// @brief 値の順序を保って1件分の入力テンソルを作成する
/// @param allocator テンソルのメモリを確保するアロケータ
/// @param shape バッチ次元を含む実行時形状
/// @param data サンプルの先頭アドレス
/// @param count サンプルの要素数
/// @return 入力値を格納したテンソル
template <typename T>
Ort::Value MakeTensor(OrtAllocator* allocator, const std::vector<std::int64_t>& shape,
                      const T* data, std::size_t count) {
    auto tensor = Ort::Value::CreateTensor<T>(allocator, shape.data(), shape.size());
    std::copy_n(data, count, tensor.template GetTensorMutableData<T>());
    return tensor;
}

/// @brief モデルの入出力を検証して各入力の実行時形状を確定する
/// @param session 検証対象の推論セッション
/// @param[in,out] metadata バッチ次元を含む実行時形状を記録する推論仕様
/// @throws std::invalid_argument 入出力が対応する型や形状に合わない場合
void ValidateModel(const Ort::Session& session, InferenceMetadata& metadata) {
    auto& specs = metadata.inputs;
    if (session.GetInputCount() != specs.size() || session.GetOutputCount() != 1) {
        throw std::invalid_argument("ONNX model input or output count does not match the JSON metadata");
    }
    const Ort::AllocatorWithDefaultOptions allocator;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto name = session.GetInputNameAllocated(i, allocator);
        const auto spec = std::find_if(specs.begin(), specs.end(), [&](const InferenceInput& candidate) {
            return candidate.name == name.get();
        });
        if (spec == specs.end()) {
            throw std::invalid_argument(std::string("Unknown model input: ") + name.get());
        }
        const auto info = session.GetInputTypeInfo(i);
        if (info.GetONNXType() != ONNX_TYPE_TENSOR) {
            throw std::invalid_argument("Expected tensor input: " + spec->name);
        }
        const auto tensor = info.GetTensorTypeAndShapeInfo();
        const auto shape = tensor.GetShape();
        spec->is_float = tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if (spec->is_float) {
            if (spec->shape.size() != 2) {
                throw std::invalid_argument("Expected JSON shape [x, y] for float32 input: " + spec->name);
            }
            spec->tensor_shape = {1, spec->shape[1], spec->shape[0]};
        } else if (tensor.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) {
            spec->tensor_shape = spec->shape;
            if (shape.size() == spec->shape.size() + 1) {
                spec->tensor_shape.insert(spec->tensor_shape.begin(), 1);
            }
        } else {
            throw std::invalid_argument("Expected uint8 or float32 input: " + spec->name);
        }
        if (!CompatibleShape(shape, spec->tensor_shape)) {
            throw std::invalid_argument("Incompatible input shape: " + spec->name);
        }
    }
    const auto name = session.GetOutputNameAllocated(0, allocator);
    const auto output = session.GetOutputTypeInfo(0);
    if (metadata.output_name != name.get() || output.GetONNXType() != ONNX_TYPE_TENSOR) {
        throw std::invalid_argument("Incompatible ONNX output name or type");
    }
    const auto tensor = output.GetTensorTypeAndShapeInfo();
    if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        !CompatibleShape(tensor.GetShape(), {1, 2})) {
        throw std::invalid_argument("Expected float32 output with shape [1, 2]");
    }
}

}  // namespace

/// @brief 切り替え時に一緒に保持する推論セッションとメタデータ
struct Predictor::Impl {
    /// @brief ONNXとJSONを読み込んで切り替え前に互換性を検証する
    /// @param onnx_path ONNXモデルのパス
    /// @param json_path モデルに対応するJSONのパス
    Impl(const std::string& onnx_path, const std::string& json_path)
        : env(ORT_LOGGING_LEVEL_WARNING, "onnx_classifier"), session(nullptr) {
        const auto bytes = ReadFile(onnx_path);
        metadata = MetadataReader::Read(json_path);
        const Ort::SessionOptions options;
        try {
            session = Ort::Session(env, bytes.data(), bytes.size(), options);
        } catch (const Ort::Exception& error) {
            throw std::runtime_error(std::string("ONNX Runtime ") + OrtGetApiBase()->GetVersionString() +
                                     " could not load model " + onnx_path + ": " + error.what());
        }
        ValidateModel(session, metadata);
    }

    Ort::Env env;  ///< セッションの生存期間を通じて保持する実行環境
    Ort::Session session;  ///< 読み込み済みモデルの推論セッション
    InferenceMetadata metadata;  ///< セッションに対応する検証済みの入出力仕様
};

Predictor::Predictor() = default;

Predictor::Predictor(const std::string& onnx_path, const std::string& json_path) {
    LoadModel(onnx_path, json_path);
}

Predictor::~Predictor() = default;

void Predictor::LoadModel(const std::string& onnx_path, const std::string& json_path) {
    auto next = std::make_shared<Impl>(onnx_path, json_path);
    std::lock_guard<std::mutex> lock(model_mutex_);
    model_.swap(next);
}

std::shared_ptr<Predictor::Impl> Predictor::GetModel() const {
    std::lock_guard<std::mutex> lock(model_mutex_);
    return model_;
}

Prediction Predictor::RunSample(Impl& model, const Inputs& inputs, std::size_t row) {
    if (inputs.size() != model.metadata.inputs.size()) {
        throw std::invalid_argument("Unexpected input count");
    }
    const Ort::AllocatorWithDefaultOptions allocator;
    std::vector<Ort::Value> tensors;
    std::vector<const char*> names;
    for (const auto& spec : model.metadata.inputs) {
        const auto it = inputs.find(spec.name);
        if (it == inputs.end() || it->second.Shape() != spec.shape || it->second.Rows() != inputs.begin()->second.Rows()) {
            throw std::invalid_argument("Invalid input group: " + spec.name);
        }
        const auto& batch = it->second;
        if (spec.is_float != batch.IsFloat()) {
            throw std::invalid_argument("Input type does not match the model: " + spec.name);
        }
        const auto offset = row * batch.Columns();
        tensors.push_back(spec.is_float
            ? MakeTensor(allocator, spec.tensor_shape, batch.float_data_.data() + offset, batch.Columns())
            : MakeTensor(allocator, spec.tensor_shape, batch.data_.data() + offset, batch.Columns()));
        names.push_back(spec.name.c_str());
    }
    const char* output_name = model.metadata.output_name.c_str();
    const auto outputs = model.session.Run(Ort::RunOptions{nullptr}, names.data(), tensors.data(),
                                           tensors.size(), &output_name, 1);
    const auto info = outputs.front().GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        info.GetShape() != std::vector<std::int64_t>{1, 2}) {
        throw std::runtime_error("Expected float32 output with shape [1, 2]");
    }
    const float* values = outputs.front().GetTensorData<float>();
    if (!std::isfinite(values[0]) || !std::isfinite(values[1])) {
        throw std::runtime_error("Non-finite category score");
    }
    const std::size_t index = values[1] > values[0] ? 1 : 0;
    return {{{values[0], values[1]}}, index, model.metadata.labels[index]};
}

Prediction Predictor::PredictScores(const Inputs& inputs) const {
    const auto model = GetModel();
    if (!model) {
        throw std::logic_error("Load a model with category scores first");
    }
    if (inputs.empty() || inputs.begin()->second.Rows() != 1) {
        throw std::invalid_argument("PredictScores expects one sample");
    }
    return RunSample(*model, inputs, 0);
}

std::vector<int> Predictor::Predict(const Inputs& inputs) const {
    const auto model = GetModel();
    if (!model) {
        throw std::logic_error("No ONNX model has been loaded");
    }
    if (inputs.size() != model->metadata.inputs.size()) {
        throw std::invalid_argument("Input group count does not match the model metadata");
    }
    const std::size_t rows = inputs.begin()->second.Rows();
    std::vector<int> indices;
    indices.reserve(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        indices.push_back(static_cast<int>(RunSample(*model, inputs, row).index));
    }
    return indices;
}

}  // namespace onnx_classifier
