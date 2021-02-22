#include "hdfexporter.h"

#include <cstring>
#include <cmath>
#include <limits>

#include <cuda_gl_interop.h>
#include <cuda.h>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include <glm/gtx/norm.hpp>

#include "utils.h"

#include <stdio.h>

const int MAX_ARRAY_LAYERS = 128;

__device__ glm::vec4 toGLM(splatting::float4 vec) { return glm::vec4(vec.x, vec.y, vec.z, vec.w); }

__device__ glm::vec3 toGLM(splatting::float3 vec) { return glm::vec3(vec.x, vec.y, vec.z); }

__device__ glm::vec2 toGLM(splatting::float2 vec) { return glm::vec2(vec.x, vec.y); }


#define SWAP(a, b) if(isnan(points[closest[a]].position.x) || isnan(points[closest[a]].position.y) || isnan(points[closest[a]].position.z) || \
                      (view*toGLM(points[closest[b]].position)).z * (view*toGLM(points[closest[b]].position)).z < \
                      (view*toGLM(points[closest[a]].position)).z * (view*toGLM(points[closest[a]].position)).z) { \
                      uint32_t tmp = closest[a]; \
                      closest[a] = closest[b]; \
                      closest[b] = tmp; \
                   }

__device__ bool distanceSquared(float x1, float y1, float z1, float x2, float y2, float z2) {
  return glm::pow(x1-x2, 2.0f)+glm::pow(y1-y2, 2.0f)+glm::pow(z1-z2, 2.0f);
}

template<unsigned int num_closest>
__global__ void test_kernel(splatting::Point* points, size_t pointCount, cudaTextureObject_t indexTexture, cudaTextureObject_t accCountTexture, int width, int height, float* result, const glm::mat4 view) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  
  //Initialize result
  for(uint32_t i = 0; i < num_closest; i++) {
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 0] = nanf("0");
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 1] = nanf("0");
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 2] = nanf("0"); // position
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 3] = 0.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 4] = 1.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 5] = 0.0f; // normal
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 6] = 0.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 7] = 0.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 8] = 0.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 9] = 0.0f; // covariance1
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 10] = 0.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 11] = 0.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 12] = 0.0f;
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 13] = 0.0f; // covariance2
    result[x * num_closest * height * 15 + y * num_closest * 15 + i * 15 + 14] = 0.0f; // confidence
  }

  //Find indices of closest points
  uint32_t count = tex2D<uint32_t>(accCountTexture, x, y);
  uint32_t closest[num_closest] = {0};
  float squaredDistances[num_closest] = {0};
  uint32_t used = 0;
  for(uint32_t i = 0; i < count; i++) {
    uint32_t index = tex2DLayered<uint32_t>(indexTexture, x, y, i);

    //Save point if less than num_closest points are saved
    if(used < num_closest) {
      closest[used] = index;
      squaredDistances[used] = (view * toGLM(points[index].position)).z * (view * toGLM(points[index].position)).z;
      used++;
      continue;
    }

    //Find saved point with largest distance
    uint32_t overwriteIndex = 0;
    float largestSquaredDistance = nanf("0");
    for(uint32_t k = 0; k < num_closest; k++) {
      if(isnan(largestSquaredDistance) || largestSquaredDistance < squaredDistances[k]) {
        overwriteIndex = k;
        largestSquaredDistance = squaredDistances[k];
      }
    }
    //Overwrite if new point is closer
    float squaredDistance = (view*toGLM(points[index].position)).z * (view*toGLM(points[index].position)).z;
    if(squaredDistance < largestSquaredDistance) {
      closest[overwriteIndex] = index;
      squaredDistances[overwriteIndex] = squaredDistance;
    }
  }

  //Sort nearest point indices via bubble sort
  for (uint32_t n = num_closest; n > 1; n--) {
    for (uint32_t i = 0; i < n - 1; i++) {
      SWAP(i, i + 1)
    }
  }

  //Write result
  for(uint32_t i = 0; i < used; i++) {
    glm::vec4 viewSpacePos = view * toGLM(points[closest[i]].position);
    glm::vec4 viewSpaceNormal = glm::transpose(glm::inverse(view)) * toGLM(points[closest[i]].normal);
    // extract covariance according to convention in finalacc.frac
    glm::vec4 covariance1 = toGLM(points[closest[i]].covariance1);
    glm::vec4 covariance2 = toGLM(points[closest[i]].covariance2);

    // clang-format off
    glm::mat3 sigma = glm::mat3(
        covariance1.x, covariance2.x, covariance2.y,
        covariance2.x, covariance1.y, covariance2.z,
        covariance2.y, covariance2.z, covariance1.z
    );
    // clang-format on

    glm::mat3 sigmaView = glm::mat3(view) * sigma * glm::transpose(glm::mat3(view));

    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 0] = viewSpacePos.x;
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 1] = viewSpacePos.y;
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 2] = viewSpacePos.z; // position

    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 3] = viewSpaceNormal.x;
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 4] = viewSpaceNormal.y;
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 5] = viewSpaceNormal.z; // normal

    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 6] = sigmaView[0][0];
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 7] = sigmaView[1][1];
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 8] = sigmaView[2][2];
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 9] = covariance1.w; // covariance1

    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 10] = sigmaView[0][1];
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 11] = sigmaView[0][2];
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 12] = sigmaView[1][2];
    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 13] = covariance2.w; // covariance2

    result[x * height * num_closest * 15 + y * num_closest * 15 + i * 15 + 14] =
        points[closest[i]].confidence; // confidence
  }
}

void splatting::HDFExporter::computeResultBuffer(splatting::PointCloudMLS* pcl, const glm::mat4& view) {
  if(pcl->size() == 0)
    return;
  
  //Initialize VBO access
  m_bufferGraphicsResource = 0;
  checkCudaErrors(cudaGraphicsGLRegisterBuffer(&m_bufferGraphicsResource, pcl->m_vbo, cudaGraphicsRegisterFlagsReadOnly));
  checkCudaErrors(cudaGraphicsMapResources(1, &m_bufferGraphicsResource));
  m_bufferSize = 0;
  m_bufferArray = nullptr;
  checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void**)&m_bufferArray, &m_bufferSize, m_bufferGraphicsResource));
  m_bufferSize /= sizeof(Point);

  //Initialize TEXTURE_2D_ARRAY access

  // create 3D array...
  CUarray texRefArray;

  CUDA_ARRAY3D_DESCRIPTOR layeredTextureDescr;
  layeredTextureDescr.Width = pcl->m_frameBufferWidth;
  layeredTextureDescr.Height = pcl->m_frameBufferHeight;
  layeredTextureDescr.Depth = MAX_ARRAY_LAYERS;
  layeredTextureDescr.Format = CU_AD_FORMAT_UNSIGNED_INT32;
  layeredTextureDescr.NumChannels = 1;
  layeredTextureDescr.Flags = CUDA_ARRAY3D_LAYERED;

  cuArray3DCreate(&texRefArray, &layeredTextureDescr);

  m_indexGraphicsResource = 0;
  checkCudaErrors(cudaGraphicsGLRegisterImage(&m_indexGraphicsResource, pcl->m_indexTexture,  GL_TEXTURE_2D_ARRAY, cudaGraphicsRegisterFlagsReadOnly));
  checkCudaErrors(cudaGraphicsMapResources(1, &m_indexGraphicsResource));

  // copy texture layers into 3D array
  CUDA_MEMCPY3D layerCopyDescr;
  layerCopyDescr.srcMemoryType = CU_MEMORYTYPE_ARRAY;
  layerCopyDescr.srcXInBytes = 0;
  layerCopyDescr.srcZ = 0;
  layerCopyDescr.srcY = 0;
  layerCopyDescr.srcLOD = 0;

  layerCopyDescr.dstMemoryType = CU_MEMORYTYPE_ARRAY;
  layerCopyDescr.dstLOD = 0;

  layerCopyDescr.WidthInBytes = layeredTextureDescr.NumChannels * pcl->m_frameBufferWidth * 4;
  layerCopyDescr.Height = pcl->m_frameBufferHeight;
  layerCopyDescr.Depth = 1;
  layerCopyDescr.dstArray = texRefArray;

  for (int i = 0; i < MAX_ARRAY_LAYERS; i++) {
    layerCopyDescr.dstXInBytes = 0;
    layerCopyDescr.dstY = 0;
    layerCopyDescr.dstZ = i;
    m_indexArray = 0;
    checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&m_indexArray, m_indexGraphicsResource, i, 0));
    layerCopyDescr.srcArray = (CUarray)m_indexArray;
    if (cuMemcpy3D(&layerCopyDescr) != CUDA_SUCCESS) {
      throw std::runtime_error("Failed to copy texture array layer " + i);
    }
  }

  cudaResourceDesc cudaResDesc;
  memset(&cudaResDesc, 0, sizeof(cudaResDesc));
  cudaResDesc.resType = cudaResourceTypeArray;
  cudaResDesc.res.array.array = (cudaArray_t)texRefArray;
  cudaTextureDesc cudaTexDesc;
  memset(&cudaTexDesc, 0, sizeof(cudaTexDesc));
  cudaTexDesc.addressMode[0] = cudaAddressModeClamp;
  cudaTexDesc.addressMode[1] = cudaAddressModeClamp;
  cudaTexDesc.addressMode[2] = cudaAddressModeClamp;
  cudaTexDesc.filterMode = cudaFilterModePoint;
  cudaTexDesc.readMode = cudaReadModeElementType;
  cudaTexDesc.sRGB = 0;
  cudaTexDesc.normalizedCoords = 0;
  cudaTexDesc.disableTrilinearOptimization = 0;
  m_indexTextureObject = 0;
  checkCudaErrors(cudaCreateTextureObject(&m_indexTextureObject, &cudaResDesc, &cudaTexDesc, nullptr));

  //Initialize TEXTURE_2D access
  m_accCountGraphicsResource = 0;
  checkCudaErrors(cudaGraphicsGLRegisterImage(&m_accCountGraphicsResource, pcl->m_accCountTexture,  GL_TEXTURE_2D, cudaGraphicsRegisterFlagsReadOnly));
  checkCudaErrors(cudaGraphicsMapResources(1, &m_accCountGraphicsResource));
  m_accCountArray = 0;
  checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&m_accCountArray, m_accCountGraphicsResource, 0, 0));
  memset(&cudaResDesc, 0, sizeof(cudaResDesc));
  cudaResDesc.resType = cudaResourceTypeArray;
  cudaResDesc.res.array.array = m_accCountArray;
  memset(&cudaTexDesc, 0, sizeof(cudaTexDesc));
  cudaTexDesc.addressMode[0] = cudaAddressModeClamp;
  cudaTexDesc.addressMode[1] = cudaAddressModeClamp;
  cudaTexDesc.addressMode[2] = cudaAddressModeClamp;
  cudaTexDesc.filterMode = cudaFilterModePoint;
  cudaTexDesc.readMode = cudaReadModeElementType;
  cudaTexDesc.sRGB = 0;
  cudaTexDesc.normalizedCoords = 0;
  cudaTexDesc.disableTrilinearOptimization = 0;
  m_accCountTextureObject = 0;
  checkCudaErrors(cudaCreateTextureObject(&m_accCountTextureObject, &cudaResDesc, &cudaTexDesc, nullptr));

  //Initialize result buffer
  size_t bufferSize = pcl->m_frameBufferWidth * pcl->m_frameBufferHeight * NUM_CLOSEST * (15 * sizeof(float));
  m_cudaResultBuffer = nullptr;
  checkCudaErrors(cudaMalloc(&m_cudaResultBuffer, bufferSize));

  //Execute kernel
  size_t blockWidth = (size_t)ceilf(pcl->m_frameBufferWidth / 16.0f);
  size_t blockHeight = (size_t)ceilf(pcl->m_frameBufferHeight / 16.0f);
  dim3 gridDim(blockWidth, blockHeight, 1);
  dim3 blockDim(16, 16, 1);
  test_kernel<NUM_CLOSEST><<<gridDim, blockDim>>>(
      m_bufferArray, m_bufferSize, m_indexTextureObject, m_accCountTextureObject, pcl->m_frameBufferWidth,
      pcl->m_frameBufferHeight, m_cudaResultBuffer, view);
  checkCudaErrors(cudaPeekAtLastError());
  checkCudaErrors(cudaDeviceSynchronize());

  if(m_resultBuffer != nullptr)
    delete[] m_resultBuffer;
  m_resultBuffer = new float[pcl->m_frameBufferWidth * pcl->m_frameBufferHeight * NUM_CLOSEST * 15];
  cudaMemcpy(m_resultBuffer, m_cudaResultBuffer,
             pcl->m_frameBufferWidth * pcl->m_frameBufferHeight * NUM_CLOSEST * 15 * sizeof(float),
             cudaMemcpyDeviceToHost);

  checkCudaErrors(cudaDestroyTextureObject(m_accCountTextureObject));
  checkCudaErrors(cudaGraphicsUnmapResources(1, &m_accCountGraphicsResource));
  checkCudaErrors(cudaGraphicsUnregisterResource(m_accCountGraphicsResource));
  checkCudaErrors(cudaDestroyTextureObject(m_indexTextureObject));
  checkCudaErrors(cudaGraphicsUnmapResources(1, &m_indexGraphicsResource));
  checkCudaErrors(cudaGraphicsUnregisterResource(m_indexGraphicsResource));
  checkCudaErrors(cudaGraphicsUnmapResources(1, &m_bufferGraphicsResource));
  checkCudaErrors(cudaGraphicsUnregisterResource(m_bufferGraphicsResource));
}