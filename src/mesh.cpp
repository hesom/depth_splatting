#include "mesh.h"

#include <glm/gtc/type_ptr.hpp>

#include "tiny_obj_loader.h"
#include "utils.h"

#include "mesh.frag.h"
#include "mesh.vert.h"

namespace splatting {
Mesh::Mesh(const std::string &filepath) {
  tinyobj::attrib_t attrib;
  std::vector<tinyobj::shape_t> shapes;
  std::vector<tinyobj::material_t> materials;
  std::string warn, err;

  if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filepath.c_str())) {
    throw std::runtime_error(warn + err);
  }

  for (const auto &shape : shapes) {
    for (const auto &index : shape.mesh.indices) {
      m_vertices.push_back(attrib.vertices[3 * index.vertex_index + 0]);
      m_vertices.push_back(attrib.vertices[3 * index.vertex_index + 1]);
      m_vertices.push_back(attrib.vertices[3 * index.vertex_index + 2]);
    }
  }

  initBuffers();
}

Mesh::Mesh(const std::vector<glm::vec3> &positions, std::vector<unsigned int> indices) : m_indices(indices) {
  for (const auto &pos : positions) {
    m_vertices.push_back(pos.x);
    m_vertices.push_back(pos.y);
    m_vertices.push_back(pos.z);
  }

  initBuffers();
}

Mesh::Mesh(const std::vector<float> vertices) : m_vertices(vertices) { initBuffers(); }

void Mesh::initBuffers() {
  glGenVertexArrays(1, &m_vao);
  glBindVertexArray(m_vao);

  glGenBuffers(1, &m_vbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_vbo);

  glBufferData(GL_ARRAY_BUFFER, m_vertices.size() * sizeof(float), m_vertices.data(), GL_STATIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), reinterpret_cast<void *>(0));
  glEnableVertexAttribArray(0);

  if(m_indices.size() != 0){
    glGenBuffers(1, &m_ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, m_indices.size()*sizeof(unsigned int), m_indices.data(), GL_STATIC_DRAW);
  }

  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindVertexArray(0);

  auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
  auto vertexSourceStr = std::string(MESH_VERT_STR);
  const char *vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  auto fragmentSourceStr = std::string(MESH_FRAG_STR);
  const char *fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_program = glCreateProgram();
  glAttachShader(m_program, vertexShader);
  glAttachShader(m_program, fragmentShader);

  glLinkProgram(m_program);

  if (!checkProgram(m_program)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_program, vertexShader);
  glDetachShader(m_program, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);
}

Mesh::~Mesh() {
  glDeleteBuffers(1, &m_vbo);
  if(m_indices.size()!= 0){
    glDeleteBuffers(1, &m_ebo);
  }
  glDeleteVertexArrays(1, &m_vao);
  glDeleteProgram(m_program);
}

void Mesh::render(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  glEnable(GL_DEPTH_TEST);
  glEnable(GL_CULL_FACE);
  glUseProgram(m_program);
  auto modelviewLoc = glGetUniformLocation(m_program, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));

  auto projectionLoc = glGetUniformLocation(m_program, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));

  glBindVertexArray(m_vao);
  if(m_indices.size() == 0){
    glDrawArrays(GL_TRIANGLES, 0, m_vertices.size());
  }else{
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_ebo);
    glDrawElements(GL_TRIANGLES, m_indices.size(), GL_UNSIGNED_INT, static_cast<void*>(0));
  }

  glBindVertexArray(0);
  glUseProgram(0);

  glDisable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST);
}
} // namespace splatting