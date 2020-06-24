#include "pointcloudacc.h"

#include <algorithm>
#include "acc.frag.h"
#include "acc.vert.h"
#include "fullscreenquad.vert.h"
#include "clearacctexture.frag.h"
#include <iostream>
#include "utils.h"
#include "finalacc.frag.h"

namespace splatting {
PointCloudAcc::PointCloudAcc(int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  Point p;
  p.position = {1.0f, 1.0f, -10.0f};
  p.normal = {0.0f, 0.0f, 1.0f};
  p.color = {255, 0, 0};
  p.confidence = 1;
  p.radius = 1.0f;

  m_points = {p};

  initBuffers();
  initShaderProgram();
}
PointCloudAcc::PointCloudAcc(const std::vector<Point> &points, int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = points;

  initBuffers();
  initShaderProgram();
}
PointCloudAcc::PointCloudAcc(const std::string &filePath, int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = readPLY(filePath);
  initBuffers();
  initShaderProgram();
}
PointCloudAcc::~PointCloudAcc() {
  glDeleteTextures(1, &m_depthAccTexture);
  glDeleteTextures(1, &m_colorAccTexture);
  glDeleteTextures(1, &m_accCountTexture);

  glDeleteProgram(m_clearProgram);
  glDeleteProgram(m_finalPassProgram);
}

void PointCloudAcc::initBuffers() {
  PointCloud::initBuffers();

  GLint maxArrayLayers;
  glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &maxArrayLayers);
  m_numArrayLayers = std::min(64, maxArrayLayers);

  std::cout << "Using " << m_numArrayLayers << " Array Texture Layers" << std::endl;

  glGenTextures(1, &m_depthAccTexture);
  glBindTexture(GL_TEXTURE_2D_ARRAY, m_depthAccTexture);
  glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight, m_numArrayLayers);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_colorAccTexture);
  glBindTexture(GL_TEXTURE_2D_ARRAY, m_colorAccTexture);
  glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight, m_numArrayLayers);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

  glGenTextures(1, &m_accCountTexture);
  glBindTexture(GL_TEXTURE_2D, m_accCountTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glBindTexture(GL_TEXTURE_2D, 0);

  glGenVertexArrays(1, &m_quadVao);
  glBindVertexArray(m_quadVao);
  glGenBuffers(1, &m_quadVbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_quadVbo);
  float quadVertices[] = {// positions   // texCoords
                          -1.0f, 1.0f, 0.0f, 1.0f, -1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,

                          -1.0f, 1.0f, 0.0f, 1.0f, 1.0f,  -1.0f, 1.0f, 0.0f, 1.0f, 1.0f,  1.0f, 1.0f};
  glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), &quadVertices, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)(2 * sizeof(float)));
}

std::string PointCloudAcc::getVertexShaderSource() const { return ACC_VERT_STR; }

std::string PointCloudAcc::getFragmentShaderSource() const { return ACC_FRAG_STR; }

void PointCloudAcc::initShaderProgram(){
  PointCloud::initShaderProgram();

  auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
  auto vertexSourceStr = std::string(FULLSCREENQUAD_VERT_STR);
  const char *vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  auto fragmentSourceStr = std::string(CLEARACCTEXTURE_FRAG_STR);
  const char *fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_clearProgram = glCreateProgram();
  glAttachShader(m_clearProgram, vertexShader);
  glAttachShader(m_clearProgram, fragmentShader);

  glLinkProgram(m_clearProgram);

  if (!checkProgram(m_clearProgram)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_clearProgram, vertexShader);
  glDetachShader(m_clearProgram, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);

  vertexShader = glCreateShader(GL_VERTEX_SHADER);
  vertexSourceStr = std::string(FULLSCREENQUAD_VERT_STR);
  vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  fragmentSourceStr = std::string(FINALACC_FRAG_STR);
  fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_finalPassProgram = glCreateProgram();
  glAttachShader(m_finalPassProgram, vertexShader);
  glAttachShader(m_finalPassProgram, fragmentShader);

  glLinkProgram(m_finalPassProgram);

  if (!checkProgram(m_finalPassProgram)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_finalPassProgram, vertexShader);
  glDetachShader(m_finalPassProgram, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);

  glUseProgram(m_program);
  glBindImageTexture(0, m_depthAccTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glBindImageTexture(1, m_colorAccTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glBindImageTexture(2, m_accCountTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);

  glUseProgram(m_clearProgram);
  glBindImageTexture(0, m_depthAccTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glBindImageTexture(1, m_colorAccTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glBindImageTexture(2, m_accCountTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);

  glUseProgram(m_finalPassProgram);
  glBindImageTexture(0, m_depthAccTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glBindImageTexture(1, m_colorAccTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glBindImageTexture(2, m_accCountTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);

  glUseProgram(0);
}

void PointCloudAcc::render(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  glEnable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST); // this is important
  glDisable(GL_STENCIL_TEST);

  // clear all textures
  glUseProgram(m_clearProgram);
  glBindVertexArray(m_quadVao);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  
  glUseProgram(m_program);
  setUniformVariables(modelview, projection);
  glBindVertexArray(m_vao);
  glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, this->size());

  glUseProgram(m_finalPassProgram);
  glBindVertexArray(m_quadVao);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  glDisable(GL_CULL_FACE);
}
} // namespace splatting