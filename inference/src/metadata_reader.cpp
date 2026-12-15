#include "metadata_reader.hpp"

#include "file_io.hpp"

#include <nlohmann/json.hpp>

#include <limits>
#include <set>
#include <utility>

namespace onnx_classifier {
namespace {

using Json = nlohmann::json;

/// @brief inference_dataから入力形状と出力ラベルを検証して取り出す
/// @param data 推論仕様を含むJSONオブジェクト
/// @return 入力名と形状および出力名とカテゴリ順のラベル
InferenceMetadata ParseInferenceData(const Json& data) {
    InferenceMetadata result;
    const auto& output = data.at("output_data");
    result.output_name = output.at("name").get<std::string>();
    result.labels = output.at("labels").get<std::vector<std::string>>();
    if (result.output_name.empty() || result.labels.size() != 2 ||
        result.labels[0].empty() || result.labels[1].empty() || result.labels[0] == result.labels[1]) {
        throw std::invalid_argument("Expected two distinct nonempty category labels and an output name");
    }
    const auto& inputs = data.at("input_data");
    if (!inputs.is_array() || inputs.empty()) {
        throw std::invalid_argument("input_data must be a nonempty array");
    }
    std::set<std::string> names;
    for (const auto& input : inputs) {
        const auto name = input.at("name").get<std::string>();
        const auto& shape = input.at("shape");
        if (name.empty() || !names.insert(name).second || !shape.is_array() || shape.empty()) {
            throw std::invalid_argument("Invalid input name or shape: " + name);
        }
        InferenceInput spec{name, {}, false, {}};
        std::size_t elements = 1;
        for (const auto& dimension : shape) {
            if (!dimension.is_number_integer() || dimension <= 0 ||
                dimension > (std::numeric_limits<std::int64_t>::max)() ||
                dimension > (std::numeric_limits<std::size_t>::max)() / elements) {
                throw std::invalid_argument("Invalid shape for input: " + name);
            }
            const auto length = dimension.get<std::int64_t>();
            spec.shape.push_back(length);
            elements *= length;
        }
        result.inputs.push_back(std::move(spec));
    }
    return result;
}

}  // namespace

InferenceMetadata MetadataReader::Read(const std::string& path) {
    try {
        const auto metadata = Json::parse(ReadFile(path));
        return ParseInferenceData(metadata.at("inference_data"));
    } catch (const Json::exception& error) {
        throw std::invalid_argument("Invalid model metadata " + path + ": " + error.what());
    }
}

}  // namespace onnx_classifier
