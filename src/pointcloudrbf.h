#pragma once

#include "pointcloud.h"

namespace splatting {
class PointCloudRBF : public PointCloud {
private:
  GLuint m_depthBufferTexture[2];
  GLuint *m_colorLayerTexture;
  GLuint *m_normalLayerTexture;
  GLuint *m_centerLayerTexture;
  GLuint *m_positionLayerTexture;
  unsigned int m_numLayers;
  int m_frameBufferWidth;
  int m_frameBufferHeight;
  GLuint m_fbo;
  GLuint m_quadVbo;
  GLuint m_quadVao;
  GLuint m_peelingProgram;
  GLuint m_finalPassProgram;
  GLuint m_copyProgram;
  GLuint m_debugFbo;
  GLuint m_debugTexture;
  GLuint m_debugDepthBuffer;
  float m_maxRadius;

protected:
  virtual void initBuffers() override;
  virtual void initShaderProgram() override;

public:
  PointCloudRBF(int fbWidth, int fbHeight, unsigned int numLayers);
  PointCloudRBF(const std::vector<Point> &points, int fbWidth, int fbHeight, unsigned int numLayers);
  PointCloudRBF(const std::string &filePath, int fbWidth, int fbHeight, unsigned int numLayers);
  virtual ~PointCloudRBF();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) const override;
};
} // namespace splatting