#include "simulator.h"
#include <cuda.h>
#include <cuda_runtime.h>

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include "utils.h"

__global__ void bilateralFilter_kernel(glm::vec3 *vTex, glm::vec3 *outTex, int width, int height, float sigma_space2_inv_half = 0.2, float sigma_color2_inv_half = 0.5) {

  int y = blockIdx.x * blockDim.x + threadIdx.x;
  int x = blockIdx.y * blockDim.y + threadIdx.y;

  const int R = 6;
  const int D = R * 2 + 1;

  const int tx = min(x - D / 2.0f + D, float(height));
  const int ty = min(y - D / 2.0f + D, float(width));
  glm::vec3 sum1 = glm::vec3(0.0f);
  glm::vec3 sum2 = glm::vec3(0.0f);

  if (x < height && y < width) {
    glm::vec3 value = vTex[y * height + x];
    for (int cy = max(y - D / 2.0f, 0.0f); cy < ty; cy++) {
      for (int cx = max(x - D / 2.0f, 0.0f); cx < tx; cx++) {
        const glm::vec3 d = vTex[cy * height + cx];

        const float space2 =
            (float(x) - float(cx)) * (float(x) - float(cx)) + (float(y) - float(cy)) * (float(y) - float(cy));
        const float color2 = pow(glm::length(value - d), 2);

        const float weight = exp(-(space2 * sigma_space2_inv_half + color2 * sigma_color2_inv_half));
        
        if(d.x == 0 && d.y == 0 && d.z == 0){
          continue;
        }
        sum1 += d * weight;
        sum2 += weight;
      }
    }
    outTex[y * height + x] = sum1 / sum2;
  }
}

namespace splatting {
void Simulator::launchBilateralFilter(glm::vec3* devTexture, glm::vec3* smoothedTexture, int w, int h, float sigmaSpace, float sigmaColor) {
  size_t blockWidth = (size_t)ceilf(w / 16.0f);
  size_t blockHeight = (size_t)ceilf(h / 16.0f);
  dim3 gridDim(blockWidth, blockHeight, 1);
  dim3 blockDim(16, 16, 1);

  bilateralFilter_kernel<<<gridDim, blockDim>>>(devTexture, smoothedTexture, w, h, sigmaSpace, sigmaColor);

  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());
}

} // namespace splatting