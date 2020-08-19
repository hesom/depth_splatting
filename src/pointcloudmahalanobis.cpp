#include "pointcloudmahalanobis.h"

#include "acc.vert.h"
#include "acc2.frag.h"
#include "clearacctexture2.frag.h"
#include "copy.frag.h"
#include "finalacc.frag.h"
#include "fullscreenquad.vert.h"
#include "visibility.frag.h"
#include "utils.h"
#include "visibility.vert.h"
#include <algorithm>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>

#include "globalstate.h"

namespace splatting {
PointCloudMahalanobis::PointCloudMahalanobis(int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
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
PointCloudMahalanobis::PointCloudMahalanobis(const std::vector<Point> &points, int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = points;

  initBuffers();
  initShaderProgram();
}
PointCloudMahalanobis::PointCloudMahalanobis(const std::string &filePath, int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = readPLY(filePath);
  initBuffers();
  initShaderProgram();
}
PointCloudMahalanobis::~PointCloudMahalanobis() {
  glDeleteTextures(1, &m_accCountTexture);
  glDeleteTextures(1, &m_indexTexture);
  glDeleteTextures(1, &m_debugTexture);
  glDeleteTextures(1, &m_debugDepthBuffer);

  glDeleteTextures(1, &m_positionTexture);
  glDeleteTextures(1, &m_viewposTexture);

  glDeleteProgram(m_clearProgram);
  glDeleteProgram(m_finalPassProgram);
  glDeleteProgram(m_visibilityPassProgram);

  glDeleteBuffers(1, &m_quadVbo);
  glDeleteVertexArrays(1, &m_quadVao);

  glDeleteTextures(1, &m_depthBufferTexture);
  glDeleteFramebuffers(1, &m_visibilityFbo);
  glDeleteFramebuffers(1, &m_fbo);
  glDeleteFramebuffers(1, &m_debugFbo);
}

void PointCloudMahalanobis::initBuffers() {
  PointCloud::initBuffers();

  GLint maxArrayLayers;
  glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &maxArrayLayers);
  m_numArrayLayers = std::min(64, maxArrayLayers);

  std::cout << "Using " << m_numArrayLayers << " Array Texture Layers" << std::endl;

  glGenTextures(1, &m_indexTexture);
  glBindTexture(GL_TEXTURE_2D_ARRAY, m_indexTexture);
  glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_R32UI, m_frameBufferWidth, m_frameBufferHeight, m_numArrayLayers);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

  glGenTextures(1, &m_accCountTexture);
  glBindTexture(GL_TEXTURE_2D, m_accCountTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_positionTexture);
  glBindTexture(GL_TEXTURE_2D, m_positionTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_viewposTexture);
  glBindTexture(GL_TEXTURE_2D, m_viewposTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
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

  glGenTextures(1, &m_depthBufferTexture);
  glBindTexture(GL_TEXTURE_2D, m_depthBufferTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32, m_frameBufferWidth, m_frameBufferHeight);

  glGenFramebuffers(1, &m_visibilityFbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_visibilityFbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_depthBufferTexture, 0);
  auto complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }

  glGenFramebuffers(1, &m_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_viewposTexture, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, m_positionTexture, 0);
  complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }
  GLenum drawBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
  glDrawBuffers(2, drawBuffers);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

  glGenFramebuffers(1, &m_debugFbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_debugFbo);
  glGenTextures(1, &m_debugTexture);
  glBindTexture(GL_TEXTURE_2D, m_debugTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_debugTexture, 0);
  glGenTextures(1, &m_debugDepthBuffer);
  glBindTexture(GL_TEXTURE_2D, m_debugDepthBuffer);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT24, m_frameBufferWidth, m_frameBufferHeight);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_debugDepthBuffer, 0);

  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
}

std::string PointCloudMahalanobis::getVertexShaderSource() const { return ACC_VERT_STR; }

std::string PointCloudMahalanobis::getFragmentShaderSource() const { return ACC2_FRAG_STR; }

void PointCloudMahalanobis::initShaderProgram() {
  std::cout << "Compiling Accumulation Shader" << std::endl;
  PointCloud::initShaderProgram();

  std::cout << "Compiling Clear Shader" << std::endl;

  auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
  auto vertexSourceStr = std::string(FULLSCREENQUAD_VERT_STR);
  const char *vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  auto fragmentSourceStr = std::string(CLEARACCTEXTURE2_FRAG_STR);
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

  std::cout << "Compiling Interpolation Shader" << std::endl;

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

  std::cout << "Compiling Visibility Shader" << std::endl;

  vertexShader = glCreateShader(GL_VERTEX_SHADER);
  vertexSourceStr = std::string(VISIBILITY_VERT_STR);
  vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  fragmentSourceStr = std::string(VISIBILITY_FRAG_STR);
  fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_visibilityPassProgram = glCreateProgram();
  glAttachShader(m_visibilityPassProgram, vertexShader);
  glAttachShader(m_visibilityPassProgram, fragmentShader);

  glLinkProgram(m_visibilityPassProgram);

  if (!checkProgram(m_visibilityPassProgram)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_visibilityPassProgram, vertexShader);
  glDetachShader(m_visibilityPassProgram, fragmentShader);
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
  fragmentSourceStr = std::string(COPY_FRAG_STR);
  fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_copyProgram = glCreateProgram();
  glAttachShader(m_copyProgram, vertexShader);
  glAttachShader(m_copyProgram, fragmentShader);

  glLinkProgram(m_copyProgram);

  if (!checkProgram(m_copyProgram)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_copyProgram, vertexShader);
  glDetachShader(m_copyProgram, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);

  glUseProgram(m_program);
  glBindImageTexture(0, m_accCountTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
  glBindImageTexture(1, m_indexTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
  glUniform1i(glGetUniformLocation(m_program, "depthBuffer"), 0);
  glUniform1i(glGetUniformLocation(m_program, "viewportWidth"), m_frameBufferWidth);
  glUniform1i(glGetUniformLocation(m_program, "viewportHeight"), m_frameBufferHeight);

  glUseProgram(m_clearProgram);
  glBindImageTexture(0, m_accCountTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
  glBindImageTexture(1, m_indexTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);

  glUseProgram(m_finalPassProgram);
  glBindImageTexture(0, m_accCountTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
  glBindImageTexture(1, m_indexTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);

  glUniform1i(glGetUniformLocation(m_finalPassProgram, "positionTexture"), 0);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "viewposTexture"), 1);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "viewportWidth"), m_frameBufferWidth);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "viewportHeight"), m_frameBufferHeight);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "iterationVis"), m_iterationVis);

  GLuint block_index = glGetProgramResourceIndex(m_finalPassProgram, GL_SHADER_STORAGE_BLOCK, "shader_data");
  glShaderStorageBlockBinding(m_finalPassProgram, block_index, 0);

  glUseProgram(0);
}

void PointCloudMahalanobis::setIterationVis(int iteration) {
  m_iterationVis = iteration;
  glUseProgram(m_finalPassProgram);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "iterationVis"), m_iterationVis);
  glUseProgram(0);
}

void PointCloudMahalanobis::incrementIterationVis() {
  m_iterationVis = std::min(10, m_iterationVis + 1);
  glUseProgram(m_finalPassProgram);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "iterationVis"), m_iterationVis);
  glUseProgram(0);
}

void PointCloudMahalanobis::decrementIterationVis() {
  m_iterationVis = std::max(0, m_iterationVis - 1);
  glUseProgram(m_finalPassProgram);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "iterationVis"), m_iterationVis);
  glUseProgram(0);
}

void PointCloudMahalanobis::render(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  glEnable(GL_CULL_FACE);
  glDisable(GL_STENCIL_TEST);

  // ----------- VISIBILITY PASS -------------------
  glBindFramebuffer(GL_FRAMEBUFFER, m_visibilityFbo);
  glClear(GL_DEPTH_BUFFER_BIT);

  glEnable(GL_DEPTH_TEST);
  glDepthMask(GL_TRUE);

  glUseProgram(m_visibilityPassProgram);

  glDrawBuffer(GL_NONE);

  auto modelviewLoc = glGetUniformLocation(m_visibilityPassProgram, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  auto projectionLoc = glGetUniformLocation(m_visibilityPassProgram, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));

  glBindVertexArray(m_vao);
  glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, this->size());
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glDrawBuffer(GL_BACK);
  glDisable(GL_DEPTH_TEST);
  glDepthMask(GL_FALSE);

  // ---------- IMAGE LOAD STORE CLEAR PASS--------------

  // clear all textures
  glUseProgram(m_clearProgram);
  glBindVertexArray(m_quadVao);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);

  // ----------- LAYER EXTRACTION PASS -------------------
  glUseProgram(m_program);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
  glClear(GL_COLOR_BUFFER_BIT);
  setUniformVariables(modelview, projection);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_depthBufferTexture);
  glBindVertexArray(m_vao);

  glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, this->size());
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);

  // ------------ INTERPOLATION PASS -----------------------
  glBindFramebuffer(GL_FRAMEBUFFER, m_debugFbo);
  glDisable(GL_DEPTH_TEST);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_vbo);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_positionTexture);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, m_viewposTexture);
  glUseProgram(m_finalPassProgram);
  modelviewLoc = glGetUniformLocation(m_finalPassProgram, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  glBindVertexArray(m_quadVao);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  // ------------- Debug Copy ------------------------
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glUseProgram(m_copyProgram);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_debugTexture);
  glDrawArrays(GL_TRIANGLES, 0, 6);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);

  // Cleanup
  glDepthMask(GL_TRUE);
  glDisable(GL_CULL_FACE);

}
} // namespace splatting