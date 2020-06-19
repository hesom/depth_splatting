#include "pointcloudcuda.h"

surface<void, cudaSurfaceType2D> surfRef;

__global__ void setRedKernel() {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  float4 red = make_float4(0.2, 0.2f, 0.2f, 1.0f);
  surf2Dwrite(red, surfRef, sizeof(float4) * x, y, cudaBoundaryModeClamp);
}

void splatting::PointCloudCUDA::testDrawToScreen() const {
  cudaBindSurfaceToArray(surfRef, m_colorArray);
  dim3 dimBlock(32, 32);
  dim3 dimGrid((m_frameBufferWidth + dimBlock.x - 1) / dimBlock.x, (m_frameBufferHeight + dimBlock.y - 1) / dimBlock.y);
  setRedKernel<<<dimGrid, dimBlock>>>();
}