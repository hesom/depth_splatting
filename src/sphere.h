#pragma once

#include "mesh.h"
#include "pointcloud.h"
#include <memory>

namespace splatting {
class Sphere : public IRenderable {
private:
  std::unique_ptr<Mesh> m_mesh;

  GLuint m_saveFbo;
  GLuint m_saveDepthTexture;
  GLuint m_saveColorTexture;

  glm::mat4 m_lastModelview;
  glm::mat4 m_lastProjection;

public:
  Sphere(unsigned int slices = 40, unsigned int stacks = 20);
  ~Sphere();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;
  virtual void saveDepthToImage(const std::string &filename) override;
  virtual void saveColorToImage(const std::string &filename) override;
};
} // namespace splatting
