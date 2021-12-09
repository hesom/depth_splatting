#pragma once

#include "pointcloud.h"

namespace splatting {
class PointCloudEWA_Anisotropic : public PointCloud {
private:
  GLuint m_visibilityPassProgram;
  GLuint m_finalPassProgram;
  GLuint m_depthAccTexture;
  GLuint m_depthBuffer;
  GLuint m_colorAccTexture;
  GLuint m_counterTexture;
  GLuint m_normalTexture;
  GLuint m_fbo;
  GLuint m_quadVao;
  GLuint m_quadVbo;

  GLuint m_copyProgram;
  GLuint m_debugFbo;
  GLuint m_debugTexture;
  GLuint m_debugDepthBuffer;

protected:
  virtual void initBuffers() override;
  virtual void initShaderProgram() override;
  virtual std::string getVertexShaderSource() const override;
  virtual std::string getFragmentShaderSource() const override;
  virtual void setUniformVariables(const glm::mat4 &modelview, const glm::mat4 &projection) const override;

public:
  PointCloudEWA_Anisotropic(int fbWidth, int fbHeight);
  PointCloudEWA_Anisotropic(const std::vector<Point> &points, int fbWidth, int fbHeight);
  PointCloudEWA_Anisotropic(const std::string &filePath, int fbWidth, int fbHeight);
  virtual ~PointCloudEWA_Anisotropic();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;
  virtual void saveDepthToImage(const std::string& filename) override;
  virtual void saveColorToImage(const std::string &filename) override;
};
} // namespace splatting