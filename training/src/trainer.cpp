#include "trainer.hpp"

#include "file_io.hpp"
#include "metadata_writer.hpp"
#include "onnx_exporter.hpp"
#include "training.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace onnx_classifier {

void Trainer::Train(const Inputs& inputs, const std::vector<int>& labels,
                    const TrainingOptions& options, const std::string& onnx_path,
                    const std::string& json_path) {
    const auto max_dimension = static_cast<std::size_t>((std::numeric_limits<int>::max)());
    if (inputs.empty() || labels.size() < 2 || labels.size() > max_dimension) {
        throw std::invalid_argument("Training requires input groups and at least two labeled rows");
    }
    if (onnx_path == json_path) {
        throw std::invalid_argument("ONNX and JSON output paths must be distinct");
    }
    const auto& categories = options.category_labels;
    if (categories.size() != 2 || categories[0].empty() || categories[1].empty() ||
        categories[0] == categories[1]) {
        throw std::invalid_argument("Two distinct nonempty category labels are required");
    }
    std::size_t zeros = 0;
    std::size_t ones = 0;
    for (const int label : labels) {
        zeros += label == 0;
        ones += label == 1;
    }
    if (zeros == 0 || ones == 0 || zeros + ones != labels.size()) {
        throw std::invalid_argument("Training labels must contain both 0 and 1 only");
    }
    std::vector<InputSpec> specs;
    std::size_t columns = 0;
    for (const auto& input : inputs) {
        const auto& batch = input.second;
        if (batch.IsFloat() || input.first.empty() || input.first.find('\0') != std::string::npos ||
            input.first == score_output_name ||
            batch.Rows() != labels.size() ||
            batch.Columns() > max_dimension - columns) {
            throw std::invalid_argument("Invalid uint8 input group, dimensions or name: " + input.first);
        }
        specs.push_back({input.first, batch.Shape()});
        columns += batch.Columns();
    }
    if (options.pca_components == 0 || options.pca_components > columns ||
        options.pca_components >= labels.size() || !std::isfinite(options.svm_c) ||
        options.svm_c <= 0 || !std::isfinite(options.svm_tolerance) || options.svm_tolerance <= 0 ||
        !std::isfinite(options.svm_gamma) || options.svm_gamma < 0.0) {
        throw std::invalid_argument("Invalid PCA component count or SVM parameters");
    }
    std::vector<double> samples;
    if (labels.size() > samples.max_size() / columns) {
        throw std::length_error("Training data is too large");
    }
    samples.resize(labels.size() * columns);
    std::size_t offset = 0;
    for (const auto& input : inputs) {
        const auto& batch = input.second;
        for (std::size_t row = 0; row < labels.size(); ++row) {
            for (std::size_t column = 0; column < batch.Columns(); ++column) {
                samples[row * columns + offset + column] =
                    batch.data_[row * batch.Columns() + column];
            }
        }
        offset += batch.Columns();
    }

    const auto fitted = Fit(samples, columns, labels, options);
    const auto model = OnnxExporter::Serialize(specs, fitted);
    const MetadataWriter metadata(specs, options, fitted.gamma, labels.size(), model.info);
    WriteFile(onnx_path, model.bytes);
    metadata.Write(json_path);
}

}  // namespace onnx_classifier
