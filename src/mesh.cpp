#include "mesh.h"

#include "globalstate.h"

#include <glm/gtc/type_ptr.hpp>

#include "tiny_obj_loader.h"
#include "utils.h"

#include "mesh.frag.h"
#include "mesh.vert.h"

#include "lodepng.h"

namespace splatting {
Mesh::Mesh(const std::string &filepath, const glm::mat4 coordinateTransform) {
  tinyobj::attrib_t attrib;
  std::vector<tinyobj::shape_t> shapes;
  std::vector<tinyobj::material_t> materials;
  std::string warn, err;

  if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filepath.c_str())) {
    throw std::runtime_error(warn + err);
  }

  for (const auto &shape : shapes) {
    for (const auto &index : shape.mesh.indices) {
      glm::vec4 currVertex;
      currVertex.x = attrib.vertices[3 * index.vertex_index + 0];
      currVertex.y = attrib.vertices[3 * index.vertex_index + 1];
      currVertex.z = attrib.vertices[3 * index.vertex_index + 2];
      currVertex.w = 1;

      currVertex = coordinateTransform * currVertex;

      m_vertices.push_back(currVertex.x);
      m_vertices.push_back(currVertex.y);
      m_vertices.push_back(currVertex.z);
    }
  }

  float nx, ny, nz = 0.0f;
  float vx1, vx2, vx3 = 0.0f;
  float vy1, vy2, vy3 = 0.0f;
  float vz1, vz2, vz3 = 0.0f;

  for (int i = 0; i < m_vertices.size() / 3; i++) {
    float x = m_vertices.at(3 * i);
    float y = m_vertices.at(3 * i + 1);
    float z = m_vertices.at(3 * i + 2);
    switch (i % 3) {
    case 0:
      vx1 = x;
      vy1 = y;
      vz1 = z;
      break;
    case 1:
      vx2 = x;
      vy2 = y;
      vz2 = z;
      break;
    case 2:
      vx3 = x;
      vy3 = y;
      vz3 = z;

      float qx, qy, qz, px, py, pz;
      qx = vx2 - vx1;
      qy = vy2 - vy1;
      qz = vz2 - vz1;

      px = vx3 - vx1;
      py = vy3 - vy1;
      pz = vz3 - vz1;

      nx = py * qz - pz * qy;
      ny = pz * qx - px * qz;
      nz = px * qy - py * qx;

      float s = sqrt(nx * nx + ny * ny + nz * nz);
      nx /= s;
      ny /= s;
      nz /= s;

      for (int j = 0; j < 3; j++) {
        m_normals.push_back(-nx);
        m_normals.push_back(-ny);
        m_normals.push_back(-nz);
      }
      break;
    }
  }

  initBuffers();
}

Mesh::Mesh(const std::vector<glm::vec3> &positions, const std::vector<glm::vec3> &normals,
           const std::vector<unsigned int> indices)
    : m_indices(indices) {
  for (const auto &pos : positions) {
    m_vertices.push_back(pos.x);
    m_vertices.push_back(pos.y);
    m_vertices.push_back(pos.z);
  }

  for(const auto &n : normals){
    m_normals.push_back(n.x);
    m_normals.push_back(n.y);
    m_normals.push_back(n.z);
  }

  initBuffers();
}

Mesh::Mesh(const std::vector<float> vertices) : m_vertices(vertices) { initBuffers(); }

void Mesh::initBuffers() {
  glGenVertexArrays(1, &m_vao);
  glBindVertexArray(m_vao);

  glGenBuffers(1, &m_vertexVbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_vertexVbo);

  glBufferData(GL_ARRAY_BUFFER, m_vertices.size() * sizeof(float), m_vertices.data(), GL_STATIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), reinterpret_cast<void *>(0));
  glEnableVertexAttribArray(0);

  glGenBuffers(1, &m_normalVbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_normalVbo);

  glBufferData(GL_ARRAY_BUFFER, m_normals.size() * sizeof(float), m_normals.data(), GL_STATIC_DRAW);
  glVertexAttribPointer(1, 3, GL_FLOAT, GL_TRUE, 3 * sizeof(float), reinterpret_cast<void *>(0));
  glEnableVertexAttribArray(1);

  if (m_indices.size() != 0) {
    glGenBuffers(1, &m_ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, m_indices.size() * sizeof(unsigned int), m_indices.data(), GL_STATIC_DRAW);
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

  glGenTextures(1, &m_saveDepthTexture);
  glBindTexture(GL_TEXTURE_2D, m_saveDepthTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, WIDTH, HEIGHT);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_saveColorTexture);
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, WIDTH, HEIGHT);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenFramebuffers(1, &m_saveFbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_saveFbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_saveDepthTexture, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_saveColorTexture, 0);
  auto complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }

  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glBindTexture(GL_TEXTURE_2D, 0);
}

Mesh::~Mesh() {
  glDeleteBuffers(1, &m_vertexVbo);
  glDeleteBuffers(1, &m_normalVbo);
  if (m_indices.size() != 0) {
    glDeleteBuffers(1, &m_ebo);
  }
  glDeleteVertexArrays(1, &m_vao);
  glDeleteProgram(m_program);

  glDeleteFramebuffers(1, &m_saveFbo);
  glDeleteTextures(1, &m_saveDepthTexture);
}

void Mesh::render(const glm::mat4 &modelview, const glm::mat4 &projection) {
  glEnable(GL_DEPTH_TEST);
  glEnable(GL_CULL_FACE);
  glUseProgram(m_program);
  auto modelviewLoc = glGetUniformLocation(m_program, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));

  auto projectionLoc = glGetUniformLocation(m_program, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));

  auto showNormaslLoc = glGetUniformLocation(m_program, "showNormals");
  glUniform1i(showNormaslLoc, g_showNormals);

  auto lightLoc = glGetUniformLocation(m_program, "lightPos");
  auto L = modelview * glm::vec4(lightPos, 1.0);
  glUniform3fv(lightLoc, 1, glm::value_ptr(L));

  glBindVertexArray(m_vao);
  if (m_indices.size() == 0) {
    glDrawArrays(GL_TRIANGLES, 0, m_vertices.size());
  } else {
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_ebo);
    glDrawElements(GL_TRIANGLES, m_indices.size(), GL_UNSIGNED_INT, static_cast<void *>(0));
  }

  glBindVertexArray(0);
  glUseProgram(0);

  glDisable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST);

  m_lastModelview = modelview;
  m_lastProjection = projection;
}

void Mesh::saveDepthToImage(const std::string &filename) {
  glBindFramebuffer(GL_FRAMEBUFFER, m_saveFbo);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  this->render(m_lastModelview, m_lastProjection);

  float *buffer = new float[WIDTH * HEIGHT];
  float *flipBuffer = new float[WIDTH * HEIGHT];
  unsigned char *byteBuffer = new unsigned char[WIDTH * HEIGHT * 2]; // 16 bit
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, buffer);
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glReadBuffer(0);

#pragma omp parallel for
  for (int row = 0; row < HEIGHT; row++) {
    memcpy(&flipBuffer[row * WIDTH], &buffer[(HEIGHT - row - 1) * WIDTH], WIDTH * sizeof(float));
  }

#pragma omp parallel for
  for (int j = 0; j < WIDTH * HEIGHT; j++) {
    float d = flipBuffer[j];

    d *= 1000.0f;

    uint16_t bytes = d;
    unsigned char lsb = bytes & 0xff;
    unsigned char msb = bytes >> 8;
    byteBuffer[2 * j + 0] = msb;
    byteBuffer[2 * j + 1] = lsb;
  }

  lodepng::encode(filename, byteBuffer, WIDTH, HEIGHT, LCT_GREY, 16U);
  delete[] buffer;
  delete[] flipBuffer;
  delete[] byteBuffer;
}

void Mesh::saveColorToImage(const std::string &filename) {
  glBindFramebuffer(GL_FRAMEBUFFER, m_saveFbo);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  this->render(m_lastModelview, m_lastProjection);

  float *buffer = new float[WIDTH * HEIGHT * 3];
  float *flipBuffer = new float[WIDTH * HEIGHT * 3];
  unsigned char *byteBuffer = new unsigned char[WIDTH * HEIGHT * 3]; // 3*8 bit
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_FLOAT, buffer);
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glReadBuffer(0);

#pragma omp parallel for
  for (int row = 0; row < HEIGHT; row++) {
    memcpy(&flipBuffer[row * WIDTH*3], &buffer[(HEIGHT - row - 1) * WIDTH*3], WIDTH * sizeof(float)*3);
  }

#pragma omp parallel for
  for (int j = 0; j < WIDTH * HEIGHT*3; j++) {
    float d = flipBuffer[j] * 255.0;

    uint8_t bytes = d;
    byteBuffer[j] = bytes;
  }

  lodepng::encode(filename, byteBuffer, WIDTH, HEIGHT, LCT_RGB);
  delete[] buffer;
  delete[] flipBuffer;
  delete[] byteBuffer;
}
} // namespace splatting