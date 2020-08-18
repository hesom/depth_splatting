#pragma once

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <thread>
#include <vector>

#include <glad/glad.h>
#include <glm/glm.hpp>

#include <cuda_runtime.h>

namespace splatting {
inline std::vector<uint8_t> read_file_binary(const std::string &pathToFile) {
  std::ifstream file(pathToFile, std::ios::binary);
  std::vector<uint8_t> fileBufferBytes;

  if (file.is_open()) {
    file.seekg(0, std::ios::end);
    size_t sizeBytes = file.tellg();
    file.seekg(0, std::ios::beg);
    fileBufferBytes.resize(sizeBytes);
    if (file.read((char *)fileBufferBytes.data(), sizeBytes))
      return fileBufferBytes;
  } else
    throw std::runtime_error("could not open binary ifstream to path " + pathToFile);
  return fileBufferBytes;
}

struct memory_buffer : public std::streambuf {
  char *p_start{nullptr};
  char *p_end{nullptr};
  size_t size;

  memory_buffer(char const *first_elem, size_t size)
      : p_start(const_cast<char *>(first_elem)), p_end(p_start + size), size(size) {
    setg(p_start, p_start, p_end);
  }

  pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
    if (dir == std::ios_base::cur)
      gbump(static_cast<int>(off));
    else
      setg(p_start, (dir == std::ios_base::beg ? p_start : p_end) + off, p_end);
    return gptr() - p_start;
  }

  pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
    return seekoff(pos, std::ios_base::beg, which);
  }
};

struct memory_stream : virtual memory_buffer, public std::istream {
  memory_stream(char const *first_elem, size_t size)
      : memory_buffer(first_elem, size), std::istream(static_cast<std::streambuf *>(this)) {}
};

class manual_timer {
  std::chrono::high_resolution_clock::time_point t0;
  double timestamp{0.0};

public:
  void start() { t0 = std::chrono::high_resolution_clock::now(); }
  void stop() {
    timestamp = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count() * 1000.0;
  }
  const double &get() { return timestamp; }
};

inline bool checkShader(GLuint shaderId, GLuint type) {
  int success;
  char infoLog[512];
  glGetShaderiv(shaderId, GL_COMPILE_STATUS, &success);

  std::string typeString;
  switch (type) {
  case GL_VERTEX_SHADER:
    typeString = "VERTEX";
    break;
  case GL_FRAGMENT_SHADER:
    typeString = "FRAGMENT";
    break;
  case GL_GEOMETRY_SHADER:
    typeString = "GEOMETRY";
    break;
  case GL_TESS_CONTROL_SHADER:
    typeString = "TESSELLATION_CONTROL";
    break;
  case GL_TESS_EVALUATION_SHADER:
    typeString = "TESSELLATION_EVALUATION";
    break;
  case GL_COMPUTE_SHADER:
    typeString = "COMPUTE";
    break;
  default:
    typeString = "UNKNOWN";
  }

  if (!success) {
    glGetShaderInfoLog(shaderId, 512, nullptr, infoLog);
    std::cout << "ERROR::SHADER::" << typeString << "::COMPILATION::FAILED\n" << infoLog << std::endl;
    return false;
  }

  return true;
}

inline bool checkProgram(GLuint program) {
  int success;
  char infoLog[512];
  glGetProgramiv(program, GL_LINK_STATUS, &success);

  if (!success) {
    glGetProgramInfoLog(program, 512, nullptr, infoLog);
    std::cout << "ERROR::PROGRAM::LINKING::FAILED\n" << infoLog << std::endl;
    return false;
  }

  return true;
}

inline bool replace(std::string &str, const std::string &from, const std::string &to) {
  size_t start_pos = str.find(from);
  if (start_pos == std::string::npos)
    return false;
  str.replace(start_pos, from.length(), to);
  return true;
}

inline void writeMat(const glm::mat4 &mat)
{
    std::cout << mat[0][0] << "," << mat[0][1] << "," << mat[0][2] << "," << mat[0][3] << std::endl;
    std::cout << mat[1][0] << "," << mat[1][1] << "," << mat[1][2] << "," << mat[1][3] << std::endl;
    std::cout << mat[2][0] << "," << mat[2][1] << "," << mat[2][2] << "," << mat[2][3] << std::endl;
    std::cout << mat[3][0] << "," << mat[3][1] << "," << mat[3][2] << "," << mat[3][3] << std::endl;
    std::cout << std::endl;
}

inline void writeVec(const glm::vec4 &vec){
  std::cout << vec.x << "," << vec.y << "," << vec.z << "," << vec.w << std::endl;
  std::cout << std::endl;
}

} // namespace splatting

#define checkCudaErrors(ans)                                                                                           \
  { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort)
      exit(code);
  }
}