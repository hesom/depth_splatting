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
    splatting::uchar3 color = p.color;
    float4 pointColor = make_float4((float)color.r / 255.0f, (float)color.g / 255.0f, (float)color.b / 255.0f, 1.0f);

    glm::vec4 pos(p.position.x, p.position.y, p.position.z, 1.0f);
    pos = proj * mv * pos;
    float posX = pos.x;
    float posY = pos.y;
    posX /= pos.w;
    posY /= pos.w;

    posX *= width;
    posY *= height;

    // printf("(%d,%d)", posX, posY);

    for (int i = -10; i < 10; i++) {
      for (int j = -10; j < 10; j++) {
        int pixelX = posX + i;
        int pixelY = posY + j;
        surf2Dwrite(pointColor, surfRef, sizeof(float4) * pixelX, pixelY, cudaBoundaryModeClamp);
      }
    }
  }
}

__global__ void clearSurfaceKernel(int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < width && y < height) {
    float4 clearColor = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    surf2Dwrite(clearColor, surfRef, sizeof(float4) * x, y, cudaBoundaryModeClamp);
  }
}

void splatting::PointCloudCUDA::testDrawToScreen(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  cudaBindSurfaceToArray(surfRef, m_colorArray);

  dim3 surfaceDimBlock(16, 16);
  dim3 surfaceDimGrid(m_frameBufferWidth / surfaceDimBlock.x + ((m_frameBufferWidth % surfaceDimBlock.x) != 0),
                      m_frameBufferHeight / surfaceDimBlock.y + ((m_frameBufferHeight % surfaceDimBlock.y) != 0));
  clearSurfaceKernel<<<surfaceDimGrid, surfaceDimBlock>>>(m_frameBufferWidth, m_frameBufferHeight);
  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());
  dim3 dimBlock(32);
  dim3 dimGrid(this->size() / dimBlock.x + ((this->size() % dimBlock.x) != 0));
  splatKernel<<<dimGrid, dimBlock>>>(m_devPtr, modelview, projection, this->size(), m_frameBufferWidth,
                                     m_frameBufferHeight);
  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());
}