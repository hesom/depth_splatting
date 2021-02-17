#include "simulator.h"
#include <cuda.h>
#include <cuda_runtime.h>

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <glm/gtx/norm.hpp>

#include <math.h>

#include "utils.h"

__global__ void bilateralFilter_kernel(glm::vec3 *vTex, glm::vec3 *outTex, int width, int height,
                                       float sigma_space = 0.2, float sigma_color = 0.5) {

  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  const int x = blockIdx.y * blockDim.y + threadIdx.y;

  const float sigma_space2_inv_half = 0.5f / (sigma_space * sigma_space);
  const float sigma_color2_inv_half = 0.5f / (sigma_color * sigma_color);
  const int D = 4;

  const int tx = min(x - D / 2 + D, height);
  const int ty = min(y - D / 2 + D, width);
  glm::vec3 sum1 = glm::vec3(0.0f);
  float sum2 = 0.0f;

  if (x < height && y < width) {
    glm::vec3 value = vTex[y * height + x];
    for (int cy = max(y - D / 2.0f, 0.0f); cy < ty; cy++) {
      for (int cx = max(x - D / 2.0f, 0.0f); cx < tx; cx++) {
        const glm::vec3 d = vTex[cy * height + cx];

        const float space2 =
            (float(x) - float(cx)) * (float(x) - float(cx)) + (float(y) - float(cy)) * (float(y) - float(cy));
        const float color2 = glm::length2(value - d);

        const float weight = exp(-(space2 * sigma_space2_inv_half + color2 * sigma_color2_inv_half));

        if (d.x == 0 && d.y == 0 && d.z == 0) {
          continue;
        }
        sum1 += d * weight;
        sum2 += weight;
      }
    }
    outTex[y * height + x] = sum1 / sum2;
  }
}

__global__ void bilateralNormalFilter_kernel(glm::vec3 *vTex, glm::vec3 *nTex, glm::vec3 *outTex, int width, int height,
                                      float sigma_space = 0.2, float sigma_color = 0.5) {
  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  const int x = blockIdx.y * blockDim.y + threadIdx.y;

  const float sigma_space2_inv_half = 0.5f / (sigma_space * sigma_space);
  const float sigma_color2_inv_half = 0.5f / (sigma_color * sigma_color);
  const int D = 6;

  const int tx = min(x - D / 2 + D, height);
  const int ty = min(y - D / 2 + D, width);
  glm::vec3 sum1 = glm::vec3(0.0f);
  float sum2 = 0.0f;

  if (x < height && y < width) {
    const glm::vec3 vertex = vTex[y * height + x];
    const glm::vec3 normal = nTex[y * height + x];

    for (int cy = max(y - D / 2.0f, 0.0f); cy < ty; cy++) {
      for (int cx = max(x - D / 2.0f, 0.0f); cx < tx; cx++) {
        const glm::vec3 v = vTex[cy * height + cx];
        const glm::vec3 n = nTex[cy * height + cx];

        const float space2 =
            (float(x) - float(cx)) * (float(x) - float(cx)) + (float(y) - float(cy)) * (float(y) - float(cy));

        const float color2 = glm::length2(vertex - v);

        const float dist = glm::pow(glm::dot(n, (vertex - v)), 2.0f);

        const float weight = exp(-(sigma_color2_inv_half * dist));

        if (v.x == 0 && v.y == 0 && v.z == 0) {
          continue;
        }
        if (n.x == 0 && n.y == 0 && n.z == 0) {
          continue;
        }

        sum1 += weight * n;
        sum2 += weight;
      }
    }

    glm::vec3 outNormal = glm::normalize(sum1 / sum2);
    if(glm::any(glm::isnan(outNormal))){
      outNormal = glm::vec3(0);
    }
    outTex[y * height + x] = outNormal;
  }
}

__device__ __forceinline__ glm::vec3 solveX_AtA_AtB_matrix3x3(const glm::vec3 diagAtA, const glm::vec3 triangleAtA,
                                                              const glm::vec3 vecAtB) {
  glm::vec3 X = glm::vec3(0.0f);
  //[ a, b, c]
  //[ b, e, f]
  //[ c, f, g]
  float a = diagAtA.x;
  float e = diagAtA.y;
  float g = diagAtA.z;
  float b = triangleAtA.x;
  float c = triangleAtA.y;
  float f = triangleAtA.z;
  float b2 = b * b;
  float c2 = c * c;
  float f2 = f * f;

  // det = -g*b^2 + 2*b*c*f - e*c^2 - a*f^2 + a*e*g
  float determinant = -g * b2 + 2.0f * b * c * f - e * c2 - a * f2 + a * e * g;
  if (fabs(determinant) > 1e-20) {
    float invDeterminantAtA = 1.0 / determinant;
    glm::vec3 diagInvAtA = glm::vec3((-f2 + e * g) * invDeterminantAtA, (-c2 + a * g) * invDeterminantAtA,
                                     (-b2 + a * e) * invDeterminantAtA);
    glm::vec3 triangleInvAtA = glm::vec3((-b * g + c * f) * invDeterminantAtA, (b * f - c * e) * invDeterminantAtA,
                                         (b * c - a * f) * invDeterminantAtA);

    {
      // X = [A, B, C] = inv(AtA) * AtB;
      X.x = diagInvAtA.x * vecAtB.x + triangleInvAtA.x * vecAtB.y + triangleInvAtA.y * vecAtB.z;
      X.y = triangleInvAtA.x * vecAtB.x + diagInvAtA.y * vecAtB.y + triangleInvAtA.z * vecAtB.z;
      X.z = triangleInvAtA.y * vecAtB.x + triangleInvAtA.z * vecAtB.y + diagInvAtA.z * vecAtB.z;
    }
  }

  return X;
}

__device__ __forceinline__ void
eigen_decomposition_matrix2x2(const glm::vec3 ABC, glm::vec2 &eigenValues,
                              glm::vec3 &eigenVec1) // the second eigenVector can be recomputed using the cross product
{
  // take the biggest radius curvature max( abs(k1), abs(k2) )
  if (ABC.y != 0) {
    float diff_ac = ABC.x - ABC.z;
    float add_ac = ABC.x + ABC.z;
    float _2b = 2.0f * ABC.y;
    float disc = sqrt(diff_ac * diff_ac + _2b * _2b);

    disc = add_ac >= 0.0f ? disc : -disc;

    eigenValues.x = 0.5f * (add_ac - disc);
    eigenValues.y = 0.5f * (add_ac + disc);

    if (fabsf(eigenValues.x) >= fabsf(eigenValues.y)) {
      eigenVec1.x = (diff_ac - disc) / _2b;
      eigenVec1.y = 1.0f;
    } else {
      float tempVal = eigenValues.x;
      eigenValues.x = eigenValues.y;
      eigenValues.y = tempVal;

      eigenVec1.x = (diff_ac + disc) / _2b;
      eigenVec1.y = 1.0f;
    }

    eigenVec1 = normalize(eigenVec1);
  } else {
    if (fabsf(ABC.x) >= fabsf(ABC.z)) {
      eigenValues.x = ABC.x;
      eigenValues.y = ABC.z;

      eigenVec1.x = 1.0f;
      eigenVec1.y = 0.0f;
    } else {
      eigenValues.x = ABC.z;
      eigenValues.y = ABC.x;

      eigenVec1.x = 0.0f;
      eigenVec1.y = 1.0f;
    }
  }
}

__global__ void curvature_kernel(glm::vec2 *curvatureTex, glm::vec3 *directionTex, glm::vec3 *vTex, glm::vec3 *nTex,
                                 int width, int height, int radius, float diffDistanceThreshold) {
  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  const int x = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= height || y >= width)
    return;

  glm::vec3 normal = nTex[y * height + x];

  glm::vec2 curvature = glm::vec2(0); // principle curvatures (kappa1, kappa2)
  glm::vec3 direction = glm::vec3(0); // first principle curvature direction

  curvatureTex[y * height + x] = curvature;
  directionTex[y * height + x] = direction;

  if (glm::length(normal) == 0)
    return;

  int xmin = max(x - radius, 0);
  int xmax = min(x + radius, height - 1);
  int ymin = max(y - radius, 0);
  int ymax = min(y + radius, width - 1);

  glm::vec3 p = vTex[y * height + x];

  // local coordinate frame
  float phi = atan2f(normal.y, normal.x);
  glm::vec3 vect1 = glm::vec3(-sinf(phi), cosf(phi), 0.0f);
  glm::vec3 vect2 = glm::normalize(glm::cross(normal, vect1));

  // clang-format off
  glm::mat4 T = glm::mat4(
    vect1.x, vect2.x, normal.x, p.x,
    vect1.y, vect2.y, normal.y, p.y,
    vect1.z, vect2.z, normal.z, p.z,
    0.0f, 0.0f, 0.0f, 1.0f
  );

  T = glm::transpose(T);
  // clang-format on

  glm::mat4 Tinv = glm::inverse(T);

  // At*A =
  // [a, b, c]
  // [b, e, f]
  // [c, f, g]

  glm::vec3 diagAtA = glm::vec3(0);
  glm::vec3 triangleAtA = glm::vec3(0);
  glm::vec3 vecAtB = glm::vec3(0);

  int valid = 0;
  for (int i = xmin; i <= xmax; i++) {
    for (int j = ymin; j <= ymax; j++) {
      if (i == x && j == y)
        continue;

      glm::vec3 nqi = nTex[j * height + i];
      if (glm::length(nqi) == 0)
        continue;

      glm::vec3 qi = vTex[j * height + i];
      glm::vec3 pqi = qi - p;
      float norm_pqi = glm::length(pqi);

      if (norm_pqi == 0 || norm_pqi >= diffDistanceThreshold)
        continue;

      float inv_norm_pqi = 1.0f / norm_pqi;
      float alpha = acosf(glm::clamp(glm::dot(-normal, pqi * inv_norm_pqi), -1.0f, 1.0f));
      float beta = acosf(glm::clamp(glm::dot(normal, nqi), -1.0f, 1.0f));

      float sinAlpha = sinf(alpha);
      if (sinAlpha == 0)
        continue;

      float ki = -sinf(beta) * inv_norm_pqi / sinf(alpha);

      // transform qi to new coordinate frame
      glm::vec2 qi_trans = glm::vec2(Tinv * glm::vec4(qi, 1.0f));
      glm::vec2 n_xy = glm::vec2(Tinv * glm::vec4(nqi, 0.0f));

      if (dot(n_xy, qi_trans) < 0) {
        ki = -ki;
      }

      glm::vec3 Qi = glm::vec3(qi_trans.x, qi_trans.y, 0.0f);
      glm::vec3 pQi = glm::normalize(Qi);

      float theta = acosf(pQi.x);
      float cosTheta = cosf(theta);
      float sinTheta = sinf(theta);
      float sin2Theta = 2.0f * cosTheta * sinTheta;
      float cosTheta2 = cosTheta * cosTheta;
      float sinTheta2 = 1.0f - cosTheta2;

      diagAtA.x += cosTheta2 * cosTheta2;
      diagAtA.y += sin2Theta * sin2Theta;
      diagAtA.z += sinTheta2 * sinTheta2;

      triangleAtA.x += sin2Theta * cosTheta2;
      triangleAtA.y += cosTheta2 * sinTheta2;
      triangleAtA.z += sin2Theta * sinTheta2;

      vecAtB.x += ki * cosTheta2;
      vecAtB.y += ki * sin2Theta;
      vecAtB.z += ki * sinTheta2;

      valid++;
    }
  }

  if (valid <= 5)
    return;

  glm::vec3 ABC = solveX_AtA_AtB_matrix3x3(diagAtA, triangleAtA, vecAtB);
  glm::vec3 v1;
  glm::vec2 eigenvalues;

  eigen_decomposition_matrix2x2(ABC, eigenvalues, v1);

  glm::vec3 eigenV1Darboux = glm::vec3(v1.x, v1.y, 0.0f);
  eigenV1Darboux = glm::normalize(T * glm::vec4(eigenV1Darboux, 0.0f));
  if (eigenV1Darboux.z < 0) {
    eigenV1Darboux = -eigenV1Darboux;
  }

  direction = eigenV1Darboux;

  curvatureTex[y * height + x] = glm::vec2(eigenvalues.x, eigenvalues.y);
  directionTex[y * height + x] = direction;
}

namespace splatting {
void Simulator::launchBilateralFilter(glm::vec3 *devTexture, glm::vec3 *smoothedTexture, int w, int h, float sigmaSpace,
                                      float sigmaColor) {
  size_t blockWidth = (size_t)ceilf(w / 16.0f);
  size_t blockHeight = (size_t)ceilf(h / 16.0f);
  dim3 gridDim(blockWidth, blockHeight, 1);
  dim3 blockDim(16, 16, 1);

  bilateralFilter_kernel<<<gridDim, blockDim>>>(devTexture, smoothedTexture, w, h, sigmaSpace, sigmaColor);

  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());
}

void Simulator::launchBilateralNormalFilter(glm::vec3 *devPosTexture, glm::vec3 *devNormalTexture,
                                            glm::vec3 *smoothedTexture, int w, int h, float sigmaSpace,
                                            float sigmaColor) {
  size_t blockWidth = (size_t)ceilf(w / 16.0f);
  size_t blockHeight = (size_t)ceilf(h / 16.0f);
  dim3 gridDim(blockWidth, blockHeight, 1);
  dim3 blockDim(16, 16, 1);

  bilateralNormalFilter_kernel<<<gridDim, blockDim>>>(devPosTexture,devNormalTexture, smoothedTexture, w, h, sigmaSpace, sigmaColor);

  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());
}

void Simulator::launchCurvatureKernel(glm::vec3 *devPosTexture, glm::vec3 *devNormalTexture, glm::vec2 *outCurvTexture,
                                      glm::vec3 *outDirTexture, int w, int h, float radius, float distThresh) {
  size_t blockWidth = (size_t)ceilf(w / 16.0f);
  size_t blockHeight = (size_t)ceilf(h / 16.0f);
  dim3 gridDim(blockWidth, blockHeight, 1);
  dim3 blockDim(16, 16, 1);

  curvature_kernel<<<gridDim, blockDim>>>(outCurvTexture, outDirTexture, devPosTexture, devNormalTexture, w, h, radius,
                                          distThresh);

  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());
}

} // namespace splatting