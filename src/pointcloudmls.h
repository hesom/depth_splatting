#pragma once

#include "pointcloud.h"

namespace splatting {
class PointCloudMLS : public PointCloud {
private:
  GLuint m_indexTexture;
  GLuint m_accCountTexture;
  GLuint m_positionTexture;
  GLuint m_viewposTexture;
  int m_numArrayLayers;
  GLuint m_clearProgram;
  GLuint m_quadVao;
  GLuint m_quadVbo;
  GLuint m_finalPassProgram;
  GLuint m_fbo;

  GLuint m_copyProgram;
  GLuint m_debugFbo;
  GLuint m_debugTexture;
  GLuint m_debugDepthBuffer;

  int m_iterationVis = 0;

protected:
  virtual void initBuffers() override;
  virtual std::string getVertexShaderSource() const override;
  virtual std::string getFragmentShaderSource() const override;
  virtual void initShaderProgram() override;

public:
  PointCloudMLS(int fbWidth, int fbHeight);
  PointCloudMLS(const std::vector<Point> &points, int fbWidth, int fbHeight);
  PointCloudMLS(const std::string &filePath, int fbWidth, int fbHeight);
  virtual ~PointCloudMLS();

  void setIterationVis(int iteration);
  void incrementIterationVis();
  void decrementIterationVis();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;
  virtual void saveDepthToImage(const std::string& filename) override;
  virtual void saveColorToImage(const std::string &filename) override;
};
} // namespace splatting