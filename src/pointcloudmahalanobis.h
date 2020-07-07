#pragma once

#include "pointcloud.h"

namespace splatting {
class PointCloudMahalanobis : public PointCloud {
private:
  GLuint m_indexTexture;
  GLuint m_accCountTexture;
  GLuint m_positionTexture;
  int m_frameBufferWidth;
  int m_frameBufferHeight;
  int m_numArrayLayers;
  GLuint m_clearProgram;
  GLuint m_quadVao;
  GLuint m_quadVbo;
  GLuint m_finalPassProgram;
  GLuint m_visibilityPassProgram;
  GLuint m_visibilityFbo;
  GLuint m_fbo;
  GLuint m_depthBufferTexture;

  // for performance reasons we have to store a copy of the per point vertex data
  // to be accessed in the final render pass
  GLuint m_ssbo;

protected:
  virtual void initBuffers() override;
  virtual std::string getVertexShaderSource() const override;
  virtual std::string getFragmentShaderSource() const override;
  virtual void initShaderProgram() override;

public:
  PointCloudMahalanobis(int fbWidth, int fbHeight);
  PointCloudMahalanobis(const std::vector<Point> &points, int fbWidth, int fbHeight);
  PointCloudMahalanobis(const std::string &filePath, int fbWidth, int fbHeight);
  virtual ~PointCloudMahalanobis();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) const override;
};
} // namespace splatting