#pragma once
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <glad/glad.h>
#include <glm/glm.hpp>

#include "renderable.h"

namespace splatting {
class Mesh : public IRenderable {
private:
  std::vector<float> m_vertices;
  std::vector<float> m_normals;
  std::vector<unsigned int> m_indices;
  GLuint m_vertexVbo;
  GLuint m_normalVbo;
  GLuint m_vao;
  GLuint m_ebo;

  GLuint m_saveFbo;
  GLuint m_saveDepthTexture;
  GLuint m_saveColorTexture;
  glm::mat4 m_lastModelview;
  glm::mat4 m_lastProjection;

  GLuint m_program;

  void initBuffers();

public:
  Mesh(const std::string &filepath, const glm::mat4 coordinateTransform = glm::mat4(1));
  Mesh(const std::vector<glm::vec3> &positions, const std::vector<glm::vec3> &normals, const std::vector<unsigned int> indices);
  Mesh(const std::vector<float> vertices);

  virtual ~Mesh();

  virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;
  virtual void saveDepthToImage(const std::string &filename) override;
  virtual void saveColorToImage(const std::string &filename) override;
};
} // namespace splatting
