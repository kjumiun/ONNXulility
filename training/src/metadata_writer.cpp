#include "metadata_writer.hpp"

#include "file_io.hpp"
#include "trainer.hpp"

#include <nlohmann/json.hpp>

namespace onnx_classifier {

using Json = nlohmann::json;

MetadataWriter::MetadataWriter(const std::vector<InputSpec>& specs,
                               const TrainingOptions& options, double gamma,
                               std::size_t sample_count, const ModelInfo& model) {
    Json inputs = Json::array();
    for (const auto& spec : specs) {
        inputs.push_back({{"name", spec.name}, {"shape", spec.shape}});
    }
    const Json metadata = {
            {"onnx_version", model.onnx_version},
            {"ir_version", model.ir_version}, {"opset_version", model.opset_version},
            {"inference_data", {
                {"input_data", inputs},
                {"output_data", {{"name", score_output_name}, {"labels", options.category_labels}}}
            }},
            {"training", {{"samples", sample_count}, {"pca_components", options.pca_components},
                          {"svm_kernel", "rbf"}, {"svm_c", options.svm_c}, {"svm_gamma", gamma},
                          {"svm_tolerance", options.svm_tolerance}}}};
    json_ = metadata.dump(2) + "\n";
}

void MetadataWriter::Write(const std::string& path) const {
    WriteFile(path, json_);
}

}  // namespace onnx_classifier
