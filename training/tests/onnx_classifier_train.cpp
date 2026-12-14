#include "trainer.hpp"

#include <exception>
#include <iostream>

/// @brief テスト用の2種類のuint8入力で学習してONNXとJSONを保存する
int main(int argc, char** argv) {
    using onnx_classifier::FeatureBatch;
    using Rows = std::vector<std::vector<std::uint8_t>>;

    if (argc != 3) {
        std::cerr << "Usage: onnx_classifier_train <model.onnx> <metadata.json>\n";
        return 1;
    }

    try {
        // Each sample contains two independent matrices. Their first values encode XOR.
        Rows first(8, std::vector<std::uint8_t>(20, 128));
        Rows second = first;
        for (std::size_t i = 0; i < first.size(); ++i) {
            const int distance = i < 4 ? 3 : 2;
            first[i][0] = static_cast<std::uint8_t>(128 + (i % 4 < 2 ? -distance : distance));
            second[i][0] = static_cast<std::uint8_t>(128 + (i % 2 == 0 ? -distance : distance));
        }
        const onnx_classifier::Inputs training = {
            {"DATA_1", FeatureBatch(first, {10, 2})},
            {"DATA_2", FeatureBatch(second, {20, 1})}
        };
        onnx_classifier::TrainingOptions options;
        options.pca_components = 2;
        options.svm_c = 2.0;
        options.svm_gamma = 0.25;
        onnx_classifier::Trainer::Train(training, {0, 1, 1, 0, 0, 1, 1, 0}, options, argv[1], argv[2]);
        std::cout << "Wrote " << argv[1] << " and " << argv[2] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
