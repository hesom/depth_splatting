#include "framebufferdiff.h"
#include "utils.h"
#include <cuda_gl_interop.h>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

texture<float4, cudaTextureType2D, cudaReadModeElementType> refTex;
texture<float4, cudaTextureType2D, cudaReadModeElementType> compTex;

__global__ void MSE_kernel(float *dst, int *mask, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    float refValue = tex2D(refTex, x, y).x;
    float compValue = tex2D(compTex, x, y).x;

    if (isnan(refValue) || isinf(refValue))
      refValue = 0;
    if (isnan(compValue) || isinf(compValue))
      compValue = 0;

    if (refValue && compValue) {
      float error = refValue - compValue;
      error = error * error;
      dst[y * width + x] = error;
      mask[y * width + x] = 1;
    } else {
      dst[y * width + x] = 0;
      mask[y * width + x] = 0;
    }
  }
}

__global__ void MAE_kernel(float *dst, int *mask, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    float refValue = tex2D(refTex, x, y).x;
    float compValue = tex2D(compTex, x, y).x;

    if (isnan(refValue) || isinf(refValue))
      refValue = 0;
    if (isnan(compValue) || isinf(compValue))
      compValue = 0;

    if (refValue && compValue) {
      float error = abs(refValue - compValue);
      dst[y * width + x] = error;
      mask[y * width + x] = 1;
    } else {
      dst[y * width + x] = 0;
      mask[y * width + x] = 0;
    }
  }
}

void splatting::FrameBufferDifferenceRenderer::setupCuda() {
  checkCudaErrors(
      cudaGraphicsGLRegisterImage(&m_cudaTex1, m_colorTex1, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly));
  checkCudaErrors(
      cudaGraphicsGLRegisterImage(&m_cudaTex2, m_colorTex2, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly));

  size_t bufferSize = m_fbWidth * m_fbHeight * sizeof(float);
  checkCudaErrors(cudaMalloc(&m_deviceBuffer, bufferSize));

  bufferSize = m_fbWidth * m_fbHeight * sizeof(int);
  checkCudaErrors(cudaMalloc(&m_deviceMask, bufferSize));
}

float splatting::FrameBufferDifferenceRenderer::launchErrorKernel(splatting::FrameBufferDifferenceRenderer::ErrorType e){
  checkCudaErrors(cudaGraphicsMapResources(1, &m_cudaTex1));
  checkCudaErrors(cudaGraphicsMapResources(1, &m_cudaTex2));
  checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&m_cudaArray1, m_cudaTex1, 0, 0));
  checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&m_cudaArray2, m_cudaTex2, 0, 0));
  checkCudaErrors(cudaBindTextureToArray(refTex, m_cudaArray1));
  checkCudaErrors(cudaBindTextureToArray(compTex, m_cudaArray2));

  size_t blockWidth = (size_t)ceilf(m_fbWidth / 16.0f);
  size_t blockHeight = (size_t)ceilf(m_fbHeight / 16.0f);
  dim3 gridDim(blockWidth, blockHeight, 1);
  dim3 blockDim(16, 16, 1);

  switch(e){
    case splatting::FrameBufferDifferenceRenderer::ErrorType::MSE:
      MSE_kernel<<<gridDim, blockDim>>>(m_deviceBuffer, m_deviceMask, m_fbWidth, m_fbHeight);
      break;
    case splatting::FrameBufferDifferenceRenderer::ErrorType::MAE:
      MAE_kernel<<<gridDim, blockDim>>>(m_deviceBuffer, m_deviceMask, m_fbWidth, m_fbHeight);
      break;
  }

  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());

  thrust::device_ptr<float> dev_ptr = thrust::device_pointer_cast(m_deviceBuffer);
  thrust::device_ptr<int> mask_ptr = thrust::device_pointer_cast(m_deviceMask);

  float sum = thrust::reduce(dev_ptr, dev_ptr + m_fbWidth * m_fbHeight);
  int maskSum = thrust::reduce(mask_ptr, mask_ptr + m_fbWidth * m_fbHeight);

  cudaGraphicsUnmapResources(1, &m_cudaTex1, 0);
  cudaGraphicsUnmapResources(1, &m_cudaTex2, 0);

  float mean = sum / float(maskSum);
  return mean;
}

float splatting::FrameBufferDifferenceRenderer::computeMSE() {
  return launchErrorKernel(splatting::FrameBufferDifferenceRenderer::ErrorType::MSE);
}

float splatting::FrameBufferDifferenceRenderer::computeRMSE() {
  return sqrt(computeMSE());
}

float splatting::FrameBufferDifferenceRenderer::computeMAE() {
  return launchErrorKernel(splatting::FrameBufferDifferenceRenderer::ErrorType::MAE);
}


