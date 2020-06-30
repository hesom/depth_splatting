#pragma once

#include "pointcloud.h"

namespace splatting {
class PointCloudAcc : public PointCloud {
private:
  GLuint m_depthAccTexture;
  GLuint m_colorAccTexture;
  GLuint m_accCountTexture;
  int m_frameBufferWidth;
  int m_frameBufferHeight;
  int m_numArrayLayers;
  GLuint m_clearProgram;
  GLuint m_quadVao;
  GLuint m_quadVbo;
  GLuint m_finalPassProgram;
  GLuint m_visibilityPassProgram;
  GLuint m_visibilityFbo;
  GLuint m_depthBufferTexture;

  GLuint m_matTexture; // array texture that holds the moment matrices and At*Y

protected:
  virtual void initBuffers() override;
  virtual std::string getVertexShaderSource() const override;
  virtual std::string getFragmentShaderSource() const override;
  virtual void initShaderProgram() override;

public:
  PointCloudAcc(int fbWidth, int fbHeight);
  PointCloudAcc(const std::vector<Point> &points, int fbWidth, int fbHeight);
  PointCloudAcc(const std::string &filePath, int fbWidth, int fbHeight);
  virtual ~PointCloudAcc();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) const override;
};
} // namespace splatting
