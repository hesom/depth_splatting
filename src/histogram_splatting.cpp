#include "histogram_splatting.h"

#include <glm/gtc/type_ptr.hpp>

#include "copy.frag.h"
#include "final.frag.h"
#include "fullscreenquad.vert.h"
#include "histogram_pass.vert.h"
#include "histogram_pass.frag.h"
#include "minmax_pass.vert.h"
#include "minmax_pass.frag.h"
#include "splat.frag.h"
#include "splat_anisotropic.vert.h"
#include "splatcount_anisotropic.frag.h"
#include "clearhist.frag.h"
#include "utils.h"
#include "visibility.frag.h"
#include "visibility.vert.h"
#include <iostream>
#include <limits>

#include "globalstate.h"

#include "lodepng.h"

namespace splatting {
HistogramSplatting::HistogramSplatting(int fbWidth, int fbHeight) {
  m_frameBufferWidth = fbWidth;
  m_frameBufferHeight = fbHeight;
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

HistogramSplatting::HistogramSplatting(const std::vector<Point> &points, int fbWidth, int fbHeight) {
  m_frameBufferWidth = fbWidth;
  m_frameBufferHeight = fbHeight;
  m_points = points;

  initBuffers();
  initShaderProgram();
}
HistogramSplatting::HistogramSplatting(const std::string &filePath, int fbWidth, int fbHeight) {
  m_frameBufferWidth = fbWidth;
  m_frameBufferHeight = fbHeight;
  m_points = readPLY(filePath);
  initBuffers();
  initShaderProgram();
}

HistogramSplatting::~HistogramSplatting() {
  glDeleteTextures(1, &m_histTexture);

  glDeleteTextures(1, &m_depthAccTexture);
  glDeleteTextures(1, &m_colorAccTexture);
  glDeleteTextures(1, &m_counterTexture);

  glDeleteRenderbuffers(1, &m_depthBuffer);
  glDeleteFramebuffers(1, &m_fbo);

  glDeleteBuffers(1, &m_quadVbo);
  glDeleteVertexArrays(1, &m_quadVao);

  glDeleteProgram(m_visibilityPassProgram);
  glDeleteProgram(m_finalPassProgram);

  glDeleteFramebuffers(1, &m_debugFbo);
  glDeleteTextures(1, &m_debugDepthBuffer);
  glDeleteTextures(1, &m_debugTexture);
  glDeleteProgram(m_copyProgram);
}

void HistogramSplatting::initBuffers() {
  PointCloud::initBuffers();

  glGenTextures(1, &m_zMinMaxTexture);
  glBindTexture(GL_TEXTURE_2D, m_zMinMaxTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RG32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_zmaxTexture);
  glBindTexture(GL_TEXTURE_2D, m_zmaxTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glBindTexture(GL_TEXTURE_2D, 0);

  glGenTextures(1, &m_histTexture);
  glBindTexture(GL_TEXTURE_2D_ARRAY, m_histTexture);
  glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_R32UI, m_frameBufferWidth, m_frameBufferHeight, m_histSize);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

  glGenTextures(1, &m_depthAccTexture);
  glBindTexture(GL_TEXTURE_2D, m_depthAccTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

  glGenTextures(1, &m_colorAccTexture);
  glBindTexture(GL_TEXTURE_2D, m_colorAccTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

  glGenTextures(1, &m_counterTexture);
  glBindTexture(GL_TEXTURE_2D, m_counterTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

  glGenTextures(1, &m_normalTexture);
  glBindTexture(GL_TEXTURE_2D, m_normalTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

  glBindTexture(GL_TEXTURE_2D, 0);

  glGenRenderbuffers(1, &m_depthBuffer);
  glBindRenderbuffer(GL_RENDERBUFFER, m_depthBuffer);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, m_frameBufferWidth, m_frameBufferHeight);
  glBindRenderbuffer(GL_RENDERBUFFER, 0);

  glGenFramebuffers(1, &m_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorAccTexture, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, m_counterTexture, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, m_depthAccTexture, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT3, GL_TEXTURE_2D, m_normalTexture, 0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, m_depthBuffer);

  glGenFramebuffers(1, &m_minmaxFbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_minmaxFbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_zMinMaxTexture, 0);
  auto complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }

  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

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
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindVertexArray(0);
}

void HistogramSplatting::initShaderProgram() {
  PointCloud::initShaderProgram();

  auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
  auto vertexSourceStr = std::string(VISIBILITY_VERT_STR);
  const char *vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  auto fragmentSourceStr = std::string(VISIBILITY_FRAG_STR);
  const char *fragmentSource = fragmentSourceStr.c_str();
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
  fragmentSourceStr = std::string(FINAL_FRAG_STR);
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

  vertexShader = glCreateShader(GL_VERTEX_SHADER);
  vertexSourceStr = std::string(HISTOGRAM_PASS_VERT_STR);
  vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  fragmentSourceStr = std::string(HISTOGRAM_PASS_FRAG_STR);
  fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_histPassProgram = glCreateProgram();
  glAttachShader(m_histPassProgram, vertexShader);
  glAttachShader(m_histPassProgram, fragmentShader);

  glLinkProgram(m_histPassProgram);

  if (!checkProgram(m_histPassProgram)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_histPassProgram, vertexShader);
  glDetachShader(m_histPassProgram, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);


  // MinMax Pass Program
  vertexShader = glCreateShader(GL_VERTEX_SHADER);
  vertexSourceStr = std::string(MINMAX_PASS_VERT_STR);
  vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  fragmentSourceStr = std::string(MINMAX_PASS_FRAG_STR);
  fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_minmaxPassProgram = glCreateProgram();
  glAttachShader(m_minmaxPassProgram, vertexShader);
  glAttachShader(m_minmaxPassProgram, fragmentShader);

  glLinkProgram(m_minmaxPassProgram);

  if (!checkProgram(m_minmaxPassProgram)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_minmaxPassProgram, vertexShader);
  glDetachShader(m_minmaxPassProgram, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);

    // Clear Pass Program
  vertexShader = glCreateShader(GL_VERTEX_SHADER);
  vertexSourceStr = std::string(FULLSCREENQUAD_VERT_STR);
  vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  fragmentSourceStr = std::string(CLEARHIST_FRAG_STR);
  fragmentSource = fragmentSourceStr.c_str();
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

  glUseProgram(m_histPassProgram);
  glBindImageTexture(0, m_histTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
  glUseProgram(m_clearProgram);
  glBindImageTexture(0, m_histTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
}

std::string HistogramSplatting::getVertexShaderSource() const { return SPLAT_ANISOTROPIC_VERT_STR; }

std::string HistogramSplatting::getFragmentShaderSource() const { return SPLATCOUNT_ANISOTROPIC_FRAG_STR; }

void HistogramSplatting::setUniformVariables(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  PointCloud::setUniformVariables(modelview, projection);

  glUseProgram(m_visibilityPassProgram);
  auto modelviewLoc = glGetUniformLocation(m_visibilityPassProgram, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  auto projectionLoc = glGetUniformLocation(m_visibilityPassProgram, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));

  glUseProgram(m_histPassProgram);
  modelviewLoc = glGetUniformLocation(m_histPassProgram, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  projectionLoc = glGetUniformLocation(m_histPassProgram, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));
  auto zMinMaxLoc = glGetUniformLocation(m_histPassProgram, "zMinMaxTexture");
  glUniform1i(zMinMaxLoc, 0);

  glUseProgram(m_minmaxPassProgram);
  modelviewLoc = glGetUniformLocation(m_minmaxPassProgram, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  projectionLoc = glGetUniformLocation(m_minmaxPassProgram, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));

  glUseProgram(m_finalPassProgram);
  auto colorLoc = glGetUniformLocation(m_finalPassProgram, "colorAccTexture");
  glUniform1i(colorLoc, 0);
  auto depthLoc = glGetUniformLocation(m_finalPassProgram, "depthAccTexture");
  glUniform1i(depthLoc, 1);
  auto counterLoc = glGetUniformLocation(m_finalPassProgram, "counterTexture");
  glUniform1i(counterLoc, 2);
  auto normalLoc = glGetUniformLocation(m_finalPassProgram, "normalTexture");
  glUniform1i(normalLoc, 3);
}

void HistogramSplatting::render(const glm::mat4 &modelview, const glm::mat4 &projection) {
  glEnable(GL_CULL_FACE);

  setUniformVariables(modelview, projection);
  // minmax pass
  {
    glBindFramebuffer(GL_FRAMEBUFFER, m_minmaxFbo);
    // set min component to infinity so we can use max blending on a single target texture
    glClearColor(-std::numeric_limits<float>::max(), 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glDepthMask(GL_FALSE);
    glDisable(GL_DEPTH_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    glUseProgram(m_minmaxPassProgram);
    glEnable(GL_BLEND);
    glBlendEquation(GL_MAX);

    glBindVertexArray(m_vao);
    glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());

    glDisablei(GL_BLEND, 0);
    glDisablei(GL_BLEND, 1);

    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
  }

  // compute new histogram
  {
    glDepthMask(GL_FALSE);
    glDisable(GL_DEPTH_TEST);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);

    // clear old hist
    glUseProgram(m_clearProgram);
    auto numArrayLayersLoc = glGetUniformLocation(m_clearProgram, "histSize");
    glUniform1i(numArrayLayersLoc, m_histSize);
    glBindVertexArray(m_quadVao);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glUseProgram(m_histPassProgram);
    numArrayLayersLoc = glGetUniformLocation(m_histPassProgram, "numArrayLayers");
    glUniform1i(numArrayLayersLoc, m_histSize);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_zMinMaxTexture);

    glBindVertexArray(m_vao);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
  }

  // Visibility pass
  {
    glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(m_visibilityPassProgram);
    auto edgeRemovalLoc = glGetUniformLocation(m_visibilityPassProgram, "edgeRemoval");
    glUniform1i(edgeRemovalLoc, g_edgeRemoval);
    auto edgeThresholdLoc = glGetUniformLocation(m_visibilityPassProgram, "edgeThreshold");
    glUniform1f(edgeThresholdLoc, g_edgeThreshold);
    glDrawBuffer(GL_COLOR_ATTACHMENT0);

    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glBindVertexArray(m_vao);
    glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  }

  // Accumulation Pass
  {
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendEquationSeparate(GL_FUNC_ADD, GL_MIN);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ONE, GL_ONE);
    GLenum drawBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3};
    glDrawBuffers(4, drawBuffers);
    glUseProgram(m_program);
    auto edgeRemovalLoc = glGetUniformLocation(m_program, "edgeRemoval");
    glUniform1i(edgeRemovalLoc, g_edgeRemoval);
    auto edgeThresholdLoc = glGetUniformLocation(m_program, "edgeThreshold");
    glUniform1f(edgeThresholdLoc, g_edgeThreshold);
    glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
  }

  // Normalization pass
  {
    glBindFramebuffer(GL_FRAMEBUFFER, m_debugFbo);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glDisable(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);

    glUseProgram(m_finalPassProgram);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    auto normalLoc = glGetUniformLocation(m_finalPassProgram, "showNormals");
    glUniform1i(normalLoc, g_showNormals);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_colorAccTexture);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, m_depthAccTexture);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, m_counterTexture);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, m_normalTexture);

    glBindVertexArray(m_quadVao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
  }

  // ------------- Debug Copy ------------------------
  {
    glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(m_copyProgram);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_debugTexture);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glDisable(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);
  }
}

void HistogramSplatting::saveDepthToImage(const std::string &filename) {
  float *buffer = new float[WIDTH * HEIGHT];
  float *flipBuffer = new float[WIDTH * HEIGHT];
  unsigned char *byteBuffer = new unsigned char[WIDTH * HEIGHT * 2]; // 16 bit

  glBindTexture(GL_TEXTURE_2D, m_debugTexture);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, buffer);
  glBindTexture(GL_TEXTURE_2D, 0);

#pragma omp parallel for
  for (int row = 0; row < HEIGHT; row++) {
    memcpy(&flipBuffer[row * WIDTH], &buffer[(HEIGHT - row - 1) * WIDTH], WIDTH * sizeof(float));
  }

#pragma omp parallel for
  for (int j = 0; j < WIDTH * HEIGHT; j++) {
    float d = flipBuffer[j];

    d *= 5000.0f;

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
} // namespace splatting