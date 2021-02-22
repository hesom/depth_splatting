#pragma once

#include <glad/glad.h>
#include <glm/glm.hpp>
#include <cuda_runtime.h>

#include "pointcloudmls.h"
#include "camera.h"
#include "mesh.h"

namespace splatting {
class HDFExporter {
private:
  static cudaGraphicsResource_t m_bufferGraphicsResource;
  static size_t m_bufferSize;
  static Point* m_bufferArray;
  static cudaGraphicsResource_t m_indexGraphicsResource;
  static cudaArray_t m_indexArray;
  static cudaTextureObject_t m_indexTextureObject;
  static cudaGraphicsResource_t m_accCountGraphicsResource;
  static cudaArray_t m_accCountArray;
  static cudaTextureObject_t m_accCountTextureObject;
  static float* m_cudaResultBuffer;
  static float* m_resultBuffer;

  constexpr static unsigned int NUM_CLOSEST = 4;
public:
  static void exportPclMls(PointCloudMLS* pcl, splatting::Mesh* mesh, const glm::mat4& view);
private:
  static void computeResultBuffer(PointCloudMLS* pcl, const glm::mat4& view);
};
} // namespace splatting