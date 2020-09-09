#pragma once

#include "mesh.h"
#include "pointcloud.h"
#include <memory>

namespace splatting {
class Sphere : public IRenderable {
private:
  std::unique_ptr<Mesh> m_mesh;

public:
  Sphere(unsigned int slices=40, unsigned int stacks=20);
  ~Sphere();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) const override;
};
} // namespace splatting
