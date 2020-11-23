#include "histogram.h"
#include "utils.h"
#include <cuda_gl_interop.h>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

texture<float4, cudaTextureType2D, cudaReadModeElementType> histoRefTex;
texture<float4, cudaTextureType2D, cudaReadModeElementType> histoCompTex;

__global__ void ConvertToBufferKernel(float* out, unsigned int* invalidPixelCount, int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x < width && y < height) {
    float refValue = tex2D(histoRefTex, x, y).x;
    float compValue = tex2D(histoCompTex, x, y).x;

    if (isnan(refValue) || isinf(refValue))
      refValue = 0;
    if (isnan(compValue) || isinf(compValue))
      compValue = 0;

    if (refValue && compValue) {
      float error = abs(refValue - compValue);
      out[x*width+y] = error;
    } else {
      out[x*width+y] = 0;
      atomicAdd(invalidPixelCount, 1);
    }
  }
}

__global__ void HistogramKernel(float* in, unsigned int* out, int size, float lowerLimit, float upperLimit, unsigned int binCount) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;

  if (x < size) {
    float error = in[x];
    unsigned int index;

    if(error < lowerLimit)
      index = 0;
    else if (error > upperLimit)
      index = binCount-1;
    else
      index = binCount*(error-lowerLimit)/(upperLimit-lowerLimit);

    if(index > binCount-1)
      index = binCount-1;
    atomicAdd(out+index, 1);
  }
}

void splatting::Histogram::setupCuda() {
  checkCudaErrors(cudaGraphicsGLRegisterImage(&m_cudaTex1, m_colorTex1, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly));
  checkCudaErrors(cudaGraphicsGLRegisterImage(&m_cudaTex2, m_colorTex2, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly));

  size_t bufferSize = m_fbWidth * m_fbHeight * sizeof(float);
  checkCudaErrors(cudaMalloc(&m_errorBuffer, bufferSize));
  bufferSize = m_binCount * sizeof(unsigned int);
  checkCudaErrors(cudaMalloc(&m_distributionBuffer, bufferSize));
  checkCudaErrors(cudaMalloc(&m_invalidPixelCountBuffer, sizeof(unsigned int)));
}

void splatting::Histogram::compute(){
  checkCudaErrors(cudaGraphicsMapResources(1, &m_cudaTex1));
  checkCudaErrors(cudaGraphicsMapResources(1, &m_cudaTex2));
  checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&m_cudaArray1, m_cudaTex1, 0, 0));
  checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&m_cudaArray2, m_cudaTex2, 0, 0));
  checkCudaErrors(cudaBindTextureToArray(histoRefTex, m_cudaArray1));
  checkCudaErrors(cudaBindTextureToArray(histoCompTex, m_cudaArray2));

  size_t blockWidth = (size_t)ceilf(m_fbWidth / 16.0f);
  size_t blockHeight = (size_t)ceilf(m_fbHeight / 16.0f);
  dim3 gridDim(blockWidth, blockHeight, 1);
  dim3 blockDim(16, 16, 1);
  ConvertToBufferKernel<<<gridDim, blockDim>>>(m_errorBuffer, m_invalidPixelCountBuffer, m_fbWidth, m_fbHeight);
  
  if(m_dynamicLimits) {
    thrust::device_ptr<float> err_ptr = thrust::device_pointer_cast(m_errorBuffer);
    thrust::pair<thrust::device_ptr<float>, thrust::device_ptr<float>> extrema = thrust::minmax_element(err_ptr, err_ptr + m_fbWidth * m_fbHeight);
    m_lowerLimit = *extrema.first;
    m_upperLimit = *extrema.second;
  } else {
    m_lowerLimit = m_customLowerLimit;
    m_upperLimit = m_customUpperLimit;
  }

  size_t blockSize = (size_t)ceilf(m_fbWidth*m_fbHeight / 32.0f);
  gridDim = dim3(blockSize, 1, 1);
  blockDim = dim3(32, 1, 1);
  HistogramKernel<<<gridDim, blockDim>>>(m_errorBuffer, m_distributionBuffer, m_fbWidth*m_fbHeight, m_lowerLimit, m_upperLimit, m_binCount);

  unsigned int* tmp = new unsigned int[m_binCount];
  cudaMemcpy(tmp, m_distributionBuffer, m_binCount*sizeof(unsigned int), cudaMemcpyDeviceToHost);
  m_bins.clear();
  for(int i = 0; i < m_binCount; i++)
    m_bins.push_back(tmp[i]);
  delete[] tmp;

  if((!m_dynamicLimits && m_customLowerLimit < 0.0001) || (m_dynamicLimits && m_lowerLimit < 0.0001)) {
    tmp = new unsigned int[1];
    cudaMemcpy(tmp, m_invalidPixelCountBuffer, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    m_bins.at(0) -= tmp[0];
    delete[] tmp;
  }

  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());

  cudaGraphicsUnmapResources(1, &m_cudaTex1, 0);
  cudaGraphicsUnmapResources(1, &m_cudaTex2, 0);
}