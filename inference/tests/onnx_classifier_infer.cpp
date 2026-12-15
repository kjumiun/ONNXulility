#include "predictor.hpp"

#include <onnxruntime_c_api.h>

#include <exception>
#include <iostream>
#include <stdexcept>

/// @brief 未学習データの分類と外部モデルへの切り替えを検証する
int main(int argc, char** argv) {
    using onnx_classifier::Predictor;
    using onnx_classifier::FeatureBatch;
    using onnx_classifier::Inputs;
    using Rows = std::vector<std::vector<std::uint8_t>>;

    if (argc != 3 && argc != 5 && argc != 7) {
        std::cerr << "Usage: onnx_classifier_infer <model.onnx> <metadata.json> "
                     "[<external.onnx> <external.json> [<float.onnx> <float.json>]]\n";
        return 1;
    }

    try {
        const std::string runtime_version = OrtGetApiBase()->GetVersionString();
        std::cout << "ONNX Runtime " << runtime_version << '\n';
        Predictor predictor;
        bool rejected = false;
        try {
            predictor.Predict({});
        } catch (const std::logic_error&) {
            rejected = true;
        }
        if (!rejected) {
            throw std::runtime_error("Prediction accepted a call with no model loaded");
        }
        predictor.LoadModel(argv[1], argv[2]);
        Rows first(4, std::vector<std::uint8_t>(20, 128));
        Rows second = first;
        first[0][0] = 130;
        first[1][0] = 125;
        first[2][0] = 126;
        first[3][0] = 131;
        second[0][0] = 125;
        second[1][0] = 126;
        second[2][0] = 131;
        second[3][0] = 130;
        const Inputs holdout = {
            {"DATA_1", FeatureBatch(first, {10, 2})},
            {"DATA_2", FeatureBatch(second, {20, 1})}
        };
        const auto labels = predictor.Predict(holdout);
        if (labels != std::vector<int>{1, 0, 1, 0}) {
            throw std::runtime_error("Unexpected classification on holdout rows");
        }
        for (std::size_t i = 0; i < labels.size(); ++i) {
            const Inputs single = {
                {"DATA_1", FeatureBatch(Rows{first[i]}, {10, 2})},
                {"DATA_2", FeatureBatch(Rows{second[i]}, {20, 1})}
            };
            const auto result = predictor.PredictScores(single);
            if (result.index != static_cast<std::size_t>(labels[i]) ||
                result.label != (labels[i] == 0 ? "TRUE" : "FALSE") ||
                result.scores[result.index] <= result.scores[1 - result.index]) {
                throw std::runtime_error("Unexpected category score or label");
            }
            std::cout << result.scores[0] << ' ' << result.scores[1] << " -> " << result.label << '\n';
        }
        Inputs wrong_shape = holdout;
        wrong_shape.at("DATA_1") = FeatureBatch(first, {20, 1});
        rejected = false;
        try {
            predictor.Predict(wrong_shape);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            throw std::runtime_error("Prediction accepted an input of the wrong shape");
        }

        if (argc >= 5) {
            const Inputs external_data = {
                {"signal", FeatureBatch(Rows{{0}, {128}, {127}, {255}})}
            };
            const std::vector<int> external_labels{0, 1, 0, 1};
            predictor.LoadModel(argv[3], argv[4]);
            const auto high = predictor.PredictScores({{"signal", FeatureBatch(Rows{{255}})}});
            if (high.label != "HIGH" || high.index != 1 ||
                predictor.Predict(external_data) != external_labels) {
                throw std::runtime_error("Unexpected classification after switching to the external model");
            }

            rejected = false;
            try {
                predictor.LoadModel(argv[1], argv[4]);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected || predictor.Predict(external_data) != external_labels) {
                throw std::runtime_error("Failed reload did not preserve the active model");
            }

            predictor.LoadModel(argv[1], argv[2]);
            if (predictor.Predict(holdout) != labels) {
                throw std::runtime_error("Unexpected classification after restoring the original model");
            }
            std::cout << "External model switch and failed reload verified\n";
        }

        if (argc == 7) {
            using FloatRows = std::vector<std::vector<float>>;
            const FloatRows samples{{1, -2.5f, 3, 4, 0.25f, 6}, {1, 7, 3, 4, -1, 6}};
            rejected = false;
            try {
                predictor.Predict({
                    {"DATA_1", FeatureBatch(FloatRows(1, std::vector<float>(20)), {10, 2})},
                    {"DATA_2", FeatureBatch(Rows{second.front()}, {20, 1})}
                });
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected) {
                throw std::runtime_error("Uint8 model accepted float32 input");
            }
            predictor.LoadModel(argv[5], argv[6]);
            // The model flattens [1, 3, 2] and gathers offsets 1 and 4.
            const auto scores = predictor.PredictScores({
                {"signal", FeatureBatch(FloatRows{samples.front()}, {2, 3})}
            });
            if (scores.scores[0] != -2.5f || scores.scores[1] != 0.25f ||
                predictor.Predict({{"signal", FeatureBatch(samples, {2, 3})}}) != std::vector<int>{1, 0}) {
                throw std::runtime_error("Unexpected float32 scores or sample order");
            }
            rejected = false;
            try {
                predictor.Predict({{"signal", FeatureBatch({{1, 2, 3, 4, 5, 6}}, {2, 3})}});
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected) {
                throw std::runtime_error("Float32 model accepted uint8 input");
            }
        }

        std::cout << "Holdout predictions:";
        for (const int label : labels) {
            std::cout << ' ' << label;
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
