#pragma once

#include <glm/glm.hpp>
#include <string>

namespace splatting {
class IRenderable {
private:
  glm::mat4 m_transformation;

public:
  virtual ~IRenderable(){};

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) = 0;
  virtual void saveDepthToImage(const std::string& filename) = 0;
  virtual void saveColorToImage(const std::string &filename) = 0;
};
} // namespace splatting
