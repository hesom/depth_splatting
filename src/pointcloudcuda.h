#pragma once

#include "pointcloud.h"
#include <cuda_runtime.h>

namespace splatting {
class PointCloudCUDA : public PointCloud {
private:
  GLuint m_depthAccTexture;
  GLuint m_colorAccTexture;
  GLuint m_accCountTexture;
  int m_frameBufferWidth;
  int m_frameBufferHeight;
  cudaGraphicsResource_t m_colorTextureResource;
  cudaArray_t m_colorArray;

protected:
  virtual void initBuffers() override;

public:
  PointCloudCUDA(int fbWidth, int fbHeight);
  PointCloudCUDA(const std::vector<Point> &points, int fbWidth, int fbHeight);
  PointCloudCUDA(const std::string &filePath, int fbWidth, int fbHeight);
  virtual ~PointCloudCUDA();

  virtual void render(const glm::mat4 &modelview,
                      const glm::mat4 &projection) const override;
};
} // namespace splatting
