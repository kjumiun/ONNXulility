#include "feature_batch.hpp"

#include <stdexcept>

namespace onnx_classifier {

FeatureBatch::FeatureBatch(const std::vector<std::vector<float>>& rows,
                           const std::vector<std::int64_t>& shape)
    : rows_(rows.size()), columns_(rows.empty() ? 0 : rows.front().size()),
      shape_(shape) {
    if (columns_ == 0) {
        throw std::invalid_argument("Input groups must have at least one row and column");
    }
    if (rows_ > data_.max_size() / columns_) {
        throw std::length_error("Input group is too large");
    }
    if (shape_.size() != 2) {
        throw std::invalid_argument("Expected sample shape [width, height]");
    }
    std::size_t remaining = columns_;
    for (const auto dimension : shape_) {
        if (dimension <= 0 || static_cast<std::uint64_t>(dimension) > remaining ||
            remaining % dimension != 0) {
            throw std::invalid_argument("Invalid sample shape");
        }
        remaining /= dimension;
    }
    if (remaining != 1) {
        throw std::invalid_argument("Sample shape does not match the number of values");
    }
    data_.reserve(rows_ * columns_);
    for (const auto& row : rows) {
        if (row.size() != columns_) {
            throw std::invalid_argument("All rows in an input group must have the same width");
        }
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

}  // namespace onnx_classifier
