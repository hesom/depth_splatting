#include "pointcloudewa_anisotropic.h"

#include <glm/gtc/type_ptr.hpp>

#include "copy.frag.h"
#include "final.frag.h"
#include "fullscreenquad.vert.h"
#include "splat.frag.h"
#include "splat_anisotropic.vert.h"
#include "splatcount_anisotropic.frag.h"
#include "utils.h"
#include "visibility.frag.h"
#include "visibility.vert.h"
#include <iostream>

#include "globalstate.h"

#include "lodepng.h"

namespace splatting {
PointCloudEWA_Anisotropic::PointCloudEWA_Anisotropic(int fbWidth, int fbHeight) {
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
PointCloudEWA_Anisotropic::PointCloudEWA_Anisotropic(const std::vector<Point> &points, int fbWidth, int fbHeight) {
  m_frameBufferWidth = fbWidth;
  m_frameBufferHeight = fbHeight;
  m_points = points;

  initBuffers();
  initShaderProgram();
}
PointCloudEWA_Anisotropic::PointCloudEWA_Anisotropic(const std::string &filePath, int fbWidth, int fbHeight) {
  m_frameBufferWidth = fbWidth;
  m_frameBufferHeight = fbHeight;
  m_points = readPLY(filePath);
  initBuffers();
  initShaderProgram();
}
PointCloudEWA_Anisotropic::~PointCloudEWA_Anisotropic() {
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

void PointCloudEWA_Anisotropic::initBuffers() {
  PointCloud::initBuffers();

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

void PointCloudEWA_Anisotropic::initShaderProgram() {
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
}

std::string PointCloudEWA_Anisotropic::getVertexShaderSource() const { return SPLAT_ANISOTROPIC_VERT_STR; }

std::string PointCloudEWA_Anisotropic::getFragmentShaderSource() const { return SPLATCOUNT_ANISOTROPIC_FRAG_STR; }

void PointCloudEWA_Anisotropic::setUniformVariables(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  PointCloud::setUniformVariables(modelview, projection);

  glUseProgram(m_visibilityPassProgram);
  auto modelviewLoc = glGetUniformLocation(m_program, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  auto projectionLoc = glGetUniformLocation(m_program, "projection");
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

void PointCloudEWA_Anisotropic::render(const glm::mat4 &modelview, const glm::mat4 &projection) {
  glEnable(GL_CULL_FACE);
  glEnable(GL_DEPTH_TEST);

  setUniformVariables(modelview, projection);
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
  glDepthMask(GL_FALSE);
  glEnable(GL_BLEND);
  glBlendEquationSeparate(GL_FUNC_ADD, GL_MIN);
  glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ONE, GL_ONE);
  GLenum drawBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3};
  glDrawBuffers(4, drawBuffers);
  glUseProgram(m_program);
  edgeRemovalLoc = glGetUniformLocation(m_program, "edgeRemoval");
  glUniform1i(edgeRemovalLoc, g_edgeRemoval);
  edgeThresholdLoc = glGetUniformLocation(m_program, "edgeThreshold");
  glUniform1f(edgeThresholdLoc, g_edgeThreshold);
  glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());
  glDepthMask(GL_TRUE);
  glDisable(GL_BLEND);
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

  // ------------- Debug Copy ------------------------
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glUseProgram(m_copyProgram);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_debugTexture);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  glDisable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST);
}

void PointCloudEWA_Anisotropic::saveDepthToImage(const std::string &filename) {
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

void PointCloudEWA_Anisotropic::saveColorToImage(const std::string &filename) {
  float *buffer = new float[WIDTH * HEIGHT * 3];
  float *flipBuffer = new float[WIDTH * HEIGHT * 3];
  unsigned char *byteBuffer = new unsigned char[WIDTH * HEIGHT * 3]; // 3*8 bit
  glBindTexture(GL_TEXTURE_2D, m_debugTexture);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_FLOAT, buffer);
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glReadBuffer(0);

#pragma omp parallel for
  for (int row = 0; row < HEIGHT; row++) {
    memcpy(&flipBuffer[row * WIDTH * 3], &buffer[(HEIGHT - row - 1) * WIDTH * 3], WIDTH * sizeof(float) * 3);
  }

#pragma omp parallel for
  for (int j = 0; j < WIDTH * HEIGHT * 3; j++) {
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