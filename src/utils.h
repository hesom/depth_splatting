#pragma once

#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <thread>
#include <vector>

#include <Eigen/Dense>
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <random>

#include <cuda_runtime.h>

namespace Eigen {
namespace internal {
template <typename Scalar> struct scalar_normal_dist_op {
  static std::mt19937 rng;                       // The uniform pseudo-random algorithm
  mutable std::normal_distribution<Scalar> norm; // gaussian combinator

  EIGEN_EMPTY_STRUCT_CTOR(scalar_normal_dist_op)

  template <typename Index> inline const Scalar operator()(Index, Index = 0) const { return norm(rng); }
  inline void seed(const uint64_t &s) { rng.seed(s); }
};

template <typename Scalar> std::mt19937 scalar_normal_dist_op<Scalar>::rng;

template <typename Scalar> struct functor_traits<scalar_normal_dist_op<Scalar>> {
  enum { Cost = 50 * NumTraits<Scalar>::MulCost, PacketAccess = false, IsRepeatable = false };
};

} // end namespace internal

template <typename Scalar> class EigenMultivariateNormal {
  Matrix<Scalar, Dynamic, Dynamic> _covar;
  Matrix<Scalar, Dynamic, Dynamic> _transform;
  Matrix<Scalar, Dynamic, 1> _mean;
  internal::scalar_normal_dist_op<Scalar> randN; // Gaussian functor
  bool _use_cholesky;
  SelfAdjointEigenSolver<Matrix<Scalar, Dynamic, Dynamic>>
      _eigenSolver; // drawback: this creates a useless eigenSolver when using Cholesky decomposition, but it yields
                    // access to eigenvalues and vectors

public:
  EigenMultivariateNormal(const Matrix<Scalar, Dynamic, 1> &mean, const Matrix<Scalar, Dynamic, Dynamic> &covar,
                          const bool use_cholesky = false, const uint64_t &seed = std::mt19937::default_seed)
      : _use_cholesky(use_cholesky) {
    setMean(mean);
    setCovar(covar);
  }

  void setSeed(uint64_t seed) { randN.seed(seed); }

  void setMean(const Matrix<Scalar, Dynamic, 1> &mean) { _mean = mean; }
  void setCovar(const Matrix<Scalar, Dynamic, Dynamic> &covar) {
    _covar = covar;

    // Assuming that we'll be using this repeatedly,
    // compute the transformation matrix that will
    // be applied to unit-variance independent normals

    if (_use_cholesky) {
      Eigen::LLT<Eigen::Matrix<Scalar, Dynamic, Dynamic>> cholSolver(_covar);
      // We can only use the cholesky decomposition if
      // the covariance matrix is symmetric, pos-definite.
      // But a covariance matrix might be pos-semi-definite.
      // In that case, we'll go to an EigenSolver
      if (cholSolver.info() == Eigen::Success) {
        // Use cholesky solver
        _transform = cholSolver.matrixL();
      } else {
        throw std::runtime_error("Failed computing the Cholesky decomposition. Use solver instead");
      }
    } else {
      _eigenSolver = SelfAdjointEigenSolver<Matrix<Scalar, Dynamic, Dynamic>>(_covar);
      _transform = _eigenSolver.eigenvectors() * _eigenSolver.eigenvalues().cwiseMax(0).cwiseSqrt().asDiagonal();
    }
  }

  /// Draw nn samples from the gaussian and return them
  /// as columns in a Dynamic by nn matrix
  Matrix<Scalar, Dynamic, -1> samples(int nn) {
    return (_transform * Matrix<Scalar, Dynamic, -1>::NullaryExpr(_covar.rows(), nn, randN)).colwise() + _mean;
  }
}; // end class EigenMultivariateNormal
} // end namespace Eigen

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

inline void writeMat(const glm::mat4 &mat) {
  std::cout << mat[0][0] << "," << mat[0][1] << "," << mat[0][2] << "," << mat[0][3] << std::endl;
  std::cout << mat[1][0] << "," << mat[1][1] << "," << mat[1][2] << "," << mat[1][3] << std::endl;
  std::cout << mat[2][0] << "," << mat[2][1] << "," << mat[2][2] << "," << mat[2][3] << std::endl;
  std::cout << mat[3][0] << "," << mat[3][1] << "," << mat[3][2] << "," << mat[3][3] << std::endl;
  std::cout << std::endl;
}

inline glm::vec3 eigenvalues(const glm::mat3 &A) {
  using namespace glm;
  vec3 eigs = vec3(0);
  float p1 = pow(A[0][1], 2) + pow(A[0][2], 2) + pow(A[1][2], 2);
  if (p1 == 0) {
    eigs.x = A[0][0];
    eigs.y = A[1][1];
    eigs.z = A[2][2];
  } else {
    float q = (A[0][0] + A[1][1] + A[2][2]) / 3.0f;
    float p2 = pow(A[0][0] - q, 2) + pow(A[1][1] - q, 2) + pow(A[2][2] - q, 2) + 2.0f * p1;
    float p = sqrt(p2 / 6.0f);

    mat3 B = (1 / p) * (A - q * mat3(1));
    float r = determinant(B) / 2.0f;

    float phi = 0;
    if (r <= -1) {
      phi = glm::pi<float>() / 3.0f;
    } else if (r >= 1.0f) {
      phi = 0.0f;
    } else {
      phi = acos(r) / 3.0f;
    }

    eigs.x = q + 2.0f * p * cos(phi);
    eigs.z = q + 2.0f * p * cos(phi + (2.0f * glm::pi<float>() / 3.0f));
    eigs.y = 3 * q - eigs.x - eigs.z;
  }
  return eigs;
}

inline std::pair<glm::vec3, float> matToAxisAngle(const glm::mat3 &R) {
  float angle = glm::acos(R[0][0] + R[1][1] + R[2][2]);
  glm::vec3 axis;
  float norm = glm::sqrt(pow(R[2][1] - R[1][2], 2) + pow(R[0][2] - R[2][0], 2) + pow(R[1][0] - R[0][1], 2));
  axis.x = (R[2][1] - R[1][2]) / norm;
  axis.y = (R[0][2] - R[2][0]) / norm;
  axis.z = (R[1][0] - R[0][1]) / norm;

  return {axis, angle};
}

inline void writeVec(const glm::vec4 &vec) {
  std::cout << vec.x << "," << vec.y << "," << vec.z << "," << vec.w << std::endl;
  std::cout << std::endl;
}

inline void writeVec(const glm::vec3 &vec) {
  std::cout << vec.x << "," << vec.y << "," << vec.z << std::endl;
  std::cout << std::endl;
}

} // namespace splatting

#define checkCudaErrors(ans)                                                                                           \
  { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true) {
#ifndef NDEBUG
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort)
      exit(code);
  }
#endif
}