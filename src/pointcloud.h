#pragma once

#include <string>
#include <vector>

#include <glad/glad.h>

#include "renderable.h"
#include "types.h"

namespace splatting {
struct alignas(16) Point {
  float4 position;
  float4 normal;
  float4 covariance1;
  float4 covariance2;
  float4 color;
  float4 e1;
  float4 cameraPos;
  float2 curvature;
  float confidence;
  float radius;
  float gradIntensity;
  float gradSlope;
};

class PointCloud : public IRenderable {
private:
  GLuint m_saveFbo;
  GLuint m_saveDepthTexture;
  GLuint m_saveColorTexture;
  glm::mat4 m_lastModelview;
  glm::mat4 m_lastProjection;
  GLuint m_cmapTex;

protected:
  std::vector<Point> m_points;
  GLuint m_vbo{};
  GLuint m_dummVbo{};
  GLuint m_instance_vbo{}; // vbo with vertices of single point
  const int m_fans = 20;
  const float radius = 1.0f;
  GLuint m_vao{};
  GLuint m_pointVao{};
  GLuint m_program{};
  GLuint m_tangentFrameProgram{};
  int m_frameBufferWidth;
  int m_frameBufferHeight;

  virtual void initBuffers();
  virtual void initShaderProgram();
  virtual std::string getVertexShaderSource() const;
  virtual std::string getFragmentShaderSource() const;
  virtual std::string getGeometryShaderSource() const;
  std::vector<Point> readPLY(const std::string &path);
  virtual void setUniformVariables(const glm::mat4 &modelview, const glm::mat4 &projection) const;

public:
  PointCloud();
  PointCloud(int fbWidth, int fbHeight);
  PointCloud(const std::vector<Point> &points, int fbWidth, int fbHeight);
  PointCloud(const std::string &filePath, int fbWidth, int fbHeight);
  virtual ~PointCloud();

  decltype(m_points) getPoints() const { return m_points; }
  size_t size() const { return m_points.size(); }

  template <typename Container> void setPoints(const Container &points) {
    m_points = std::vector<Point>(points.begin(), points.end());
  }

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;
  virtual void saveDepthToImage(const std::string &filename) override;
  virtual void saveColorToImage(const std::string &filename) override;
};
} // namespace splatting
