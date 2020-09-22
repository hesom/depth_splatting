#pragma once
#include <memory>
#include <vector>

#include <glad/glad.h>
#include <glm/glm.hpp>

#include "pointcloud.h"
#include "renderable.h"
#include "utils.h"

namespace splatting {

class Simulator {
private:
  GLuint m_depthTexture;
  GLuint m_fbo;

  glm::vec3* m_devTexture;
  glm::vec3* m_devSmoothedTexture;

  void launchBilateralFilter(glm::vec3* devTexture, glm::vec3* smoothedTexture, int w, int h, float sigmaSpace = 0.2f, float sigmaColor = 0.5f);

public:
  Simulator();
  ~Simulator();
  std::vector<Point> getPointsFromDirection(const std::unique_ptr<IRenderable> &obj, const glm::mat4 &modelview);
  std::vector<Point> getPointsFromDepthFile(const std::string& filePath, const glm::mat4& extrinsics, const glm::mat3& intrinsics, float scale = 5000.0f, float offset=18.0f);

  static std::vector<Point> fuseClouds(const std::vector<Point>& pcl1, const std::vector<Point>& pcl2);
};
} // namespace splatting
