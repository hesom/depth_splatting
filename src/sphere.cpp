#include "sphere.h"

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <vector>

namespace splatting {
Sphere::Sphere(unsigned int slices, unsigned int stacks) {
  // Generate sphere points
  using namespace glm;
  std::vector<vec3> positions;
  std::vector<unsigned int> indices;

  assert(slices >= 4);
  assert(stacks >= 2);

  for (int i = 0; i <= stacks; i++) {
    float ty = static_cast<float>(i) / stacks;
    float lat = ty * pi<float>();
    for (int j = 0; j <= slices; j++) {
      float tx = static_cast<float>(j) / slices;
      float lon = tx * 2.0f * pi<float>() - half_pi<float>();
      float sinlat = sin(lat);
      float coslat = cos(lat);
      float sinlon = sin(lon);
      float coslon = cos(lon);

      vec3 pos = vec3(sinlat * coslon, coslat, sinlat * sinlon);
      positions.push_back(pos);
      if (i < stacks && j < slices) {
        indices.push_back((i + 0) * (slices + 1) + (j + 0));
        indices.push_back((i + 0) * (slices + 1) + (j + 1));
        indices.push_back((i + 1) * (slices + 1) + (j + 0));
        indices.push_back((i + 0) * (slices + 1) + (j + 1));
        indices.push_back((i + 1) * (slices + 1) + (j + 1));
        indices.push_back((i + 1) * (slices + 1) + (j + 0));
      }
    }
  }

  m_mesh = std::make_unique<Mesh>(positions, indices);
}

Sphere::~Sphere() {}

std::unique_ptr<Point> getPointsFromDirection(const glm::mat4 &modelview){
  return std::make_unique<Point>();
}

void Sphere::render(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  m_mesh->render(modelview, projection);
}
} // namespace splatting