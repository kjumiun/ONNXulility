#include "onnx_exporter.hpp"

#include "onnx.pb.h"

#include <initializer_list>
#include <stdexcept>

namespace onnx_classifier {
namespace {

using Tensor = onnx::TensorProto;
const int export_opset_version = 12;  // The exported graph uses attribute-based axes.
const int export_ir_version = onnx::IR_VERSION_2021_7_30;

/// @brief グラフの入出力テンソルに名前と要素型と形状を設定する
void SetTensorInfo(onnx::ValueInfoProto* info, const std::string& name, int type,
                   const std::vector<std::int64_t>& dimensions) {
    info->set_name(name);
    auto* tensor = info->mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(type);
    auto* shape = tensor->mutable_shape();
    for (const auto dimension : dimensions) {
        shape->add_dim()->set_dim_value(dimension);
    }
}

/// @brief 指定した入出力を持つ演算ノードをグラフに追加する
/// @return グラフが所有する追加済みノードへのポインタ
onnx::NodeProto* AddNode(onnx::GraphProto& graph, const char* op,
                         std::initializer_list<std::string> inputs, const std::string& output) {
    auto* node = graph.add_node();
    node->set_op_type(op);
    for (const auto& input : inputs) {
        node->add_input(input);
    }
    node->add_output(output);
    return node;
}

/// @brief 演算ノードに整数属性を追加する
void AddIntAttribute(onnx::NodeProto& node, const char* name, std::int64_t value) {
    auto* attribute = node.add_attribute();
    attribute->set_name(name);
    attribute->set_type(onnx::AttributeProto::INT);
    attribute->set_i(value);
}

/// @brief 演算対象の軸を要素数1のaxes属性として設定する
void SetAxis(onnx::NodeProto& node, std::int64_t axis) {
    auto* attribute = node.add_attribute();
    attribute->set_name("axes");
    attribute->set_type(onnx::AttributeProto::INTS);
    attribute->add_ints(axis);
}

/// @brief 倍精度の定数テンソルをグラフの初期値として登録する
void AddTensor(onnx::GraphProto& graph, const char* name,
               std::initializer_list<std::int64_t> shape, const std::vector<double>& values) {
    auto* tensor = graph.add_initializer();
    tensor->set_name(name);
    tensor->set_data_type(Tensor::DOUBLE);
    for (auto dimension : shape) {
        tensor->add_dims(dimension);
    }
    for (double value : values) {
        tensor->add_double_data(value);
    }
}

}  // namespace

ExportedOnnx OnnxExporter::Serialize(const std::vector<InputSpec>& specs, const FittedModel& model) {
    onnx::ModelProto proto;
    proto.set_ir_version(export_ir_version);
    proto.set_producer_name("onnx_classifier_cpp");
    proto.add_opset_import()->set_version(export_opset_version);
    auto& graph = *proto.mutable_graph();
    graph.set_name("pca_rbf_svm");

    std::vector<std::string> features;
    for (const auto& spec : specs) {
        SetTensorInfo(graph.add_input(), spec.name, Tensor::FLOAT, {1, spec.shape[1], spec.shape[0]});
        const auto prefix = "group_" + std::to_string(features.size());
        auto* flatten = AddNode(graph, "Flatten", {spec.name}, prefix + "_flat");
        AddIntAttribute(*flatten, "axis", 0);
        auto* cast = AddNode(graph, "Cast", {prefix + "_flat"}, prefix + "_double");
        AddIntAttribute(*cast, "to", Tensor::DOUBLE);
        features.push_back(prefix + "_double");
    }
    std::string combined = features.front();
    if (features.size() > 1) {
        combined = "features";
        auto* concat = AddNode(graph, "Concat", {}, combined);
        for (const auto& feature : features) {
            concat->add_input(feature);
        }
        AddIntAttribute(*concat, "axis", 1);
    }

    const auto features_count = static_cast<std::int64_t>(model.mean.size());
    const auto support_count = static_cast<std::int64_t>(model.coefficients.size());
    const auto components = static_cast<std::int64_t>(model.components.size()) / features_count;
    AddTensor(graph, "mean", {features_count}, model.mean);
    AddTensor(graph, "projection", {features_count, components}, model.components);
    AddTensor(graph, "support_vectors", {support_count, components}, model.support_vectors);
    AddTensor(graph, "coefficients", {support_count, 1}, model.coefficients);
    AddTensor(graph, "negative_gamma", {}, {-model.gamma});
    AddTensor(graph, "intercept", {}, {model.intercept});
    AddNode(graph, "Sub", {combined, "mean"}, "centered");
    AddNode(graph, "MatMul", {"centered", "projection"}, "projected");
    // Broadcast each projected row against every support vector.
    SetAxis(*AddNode(graph, "Unsqueeze", {"projected"}, "projected_rows"), 1);
    AddNode(graph, "Sub", {"projected_rows", "support_vectors"}, "differences");
    AddNode(graph, "Mul", {"differences", "differences"}, "squared_differences");
    auto& distances = *AddNode(graph, "ReduceSum", {"squared_differences"}, "squared_distances");
    SetAxis(distances, 2);
    AddIntAttribute(distances, "keepdims", 0);
    AddNode(graph, "Mul", {"squared_distances", "negative_gamma"}, "scaled_distances");
    AddNode(graph, "Exp", {"scaled_distances"}, "kernel_values");
    AddNode(graph, "MatMul", {"kernel_values", "coefficients"}, "weighted");
    AddNode(graph, "Add", {"weighted", "intercept"}, "score");
    // The signed decision value favors category 1. Column 0 gets its opposite.
    AddNode(graph, "Neg", {"score"}, "opposite");
    AddIntAttribute(*AddNode(graph, "Concat", {"opposite", "score"}, "scores"), "axis", 1);
    AddIntAttribute(*AddNode(graph, "Cast", {"scores"}, score_output_name), "to", Tensor::FLOAT);
    SetTensorInfo(graph.add_output(), score_output_name, Tensor::FLOAT, {1, 2});

    // User-provided names may coincide with internal node or initializer names.
    for (const auto& spec : specs) {
        for (const auto& node : graph.node()) {
            if (node.output(0) == spec.name) {
                throw std::invalid_argument("Input name conflicts with a graph value: " + spec.name);
            }
        }
        for (const auto& tensor : graph.initializer()) {
            if (tensor.name() == spec.name) {
                throw std::invalid_argument("Input name conflicts with an initializer: " + spec.name);
            }
        }
    }

    ExportedOnnx result;
    if (!proto.SerializeToString(&result.bytes)) {
        throw std::runtime_error("Could not serialize the ONNX model");
    }
    result.info = {ONNX_CLASSIFIER_ONNX_VERSION, export_ir_version, export_opset_version};
    return result;
}

}  // namespace onnx_classifier
