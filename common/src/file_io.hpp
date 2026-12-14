#ifndef ONNX_CLASSIFIER_FILE_IO_HPP
#define ONNX_CLASSIFIER_FILE_IO_HPP

#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace onnx_classifier {

/// @brief ファイル全体をバイト列として読み込む
/// @param path 入力ファイルのパス
/// @return 読み込んだバイト列
/// @throws std::runtime_error ファイルが空の場合または読み込めない場合
inline std::string ReadFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = file.tellg();
    if (size <= 0 || size > (std::numeric_limits<std::streamsize>::max)()) {
        throw std::runtime_error("Could not read file: " + path);
    }
    std::string bytes(static_cast<std::size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(&bytes[0], static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Could not read file: " + path);
    }
    return bytes;
}

/// @brief 指定先のファイルをバイト列で上書きする
/// @param path 出力ファイルのパス
/// @param bytes 保存するバイト列
/// @throws std::runtime_error 書き込みに失敗した場合
inline void WriteFile(const std::string& path, const std::string& bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.close();
    if (!file) {
        throw std::runtime_error("Could not write file: " + path);
    }
}

}  // namespace onnx_classifier

#endif
