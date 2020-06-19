#include "pointcloudcuda.h"
#include "utils.h"

#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

surface<void, cudaSurfaceType2D> surfRef;

__global__ void splatKernel(splatting::Point *pcl, glm::mat4 mv, glm::mat4 proj, int N, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  if (x < N) {
    splatting::Point p = pcl[0];
    splatting::float3 position;
    float4 red = make_float4(1.0f, 0.0f, 0.0f, 1.0f);

    glm::vec4 pos(p.position.x, p.position.y, p.position.z, 1.0f);
    pos = proj * mv * pos;
    int posX = (int)pos.x * width;
    int posY = (int)pos.y * height;

    // printf("(%d,%d)", posX, posY);

    for (int i = -10; i < 10; i++) {
      for (int j = -10; j < 10; j++) {
        int pixelX = posX + i;
        int pixelY = posY + j;
        surf2Dwrite(red, surfRef, sizeof(float4) * pixelX, pixelY, cudaBoundaryModeClamp);
      }
    }
  }
}

void splatting::PointCloudCUDA::testDrawToScreen(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  cudaBindSurfaceToArray(surfRef, m_colorArray);
  dim3 dimBlock(32);
  dim3 dimGrid(this->size() / dimBlock.x + ((this->size() % dimBlock.x) != 0));
  splatKernel<<<dimGrid, dimBlock>>>(m_devPtr, modelview, projection, this->size(), m_frameBufferWidth,
                                     m_frameBufferHeight);
  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());
}