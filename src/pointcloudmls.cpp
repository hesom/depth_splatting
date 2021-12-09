#include "pointcloudmls.h"

#include "acc.frag.h"
#include "acc.vert.h"
#include "clearacctexture.frag.h"
#include "copy.frag.h"
#include "finalacc.frag.h"
#include "fullscreenquad.vert.h"
#include "utils.h"
#include <algorithm>
#include <glm/gtc/type_ptr.hpp>
#include <iostream>

#include "lodepng.h"

#include "globalstate.h"

namespace splatting {
PointCloudMLS::PointCloudMLS(int fbWidth, int fbHeight) {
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
PointCloudMLS::PointCloudMLS(const std::vector<Point> &points, int fbWidth, int fbHeight) {
  m_frameBufferWidth = fbWidth;
  m_frameBufferHeight = fbHeight;
  m_points = points;

  initBuffers();
  initShaderProgram();
}
PointCloudMLS::PointCloudMLS(const std::string &filePath, int fbWidth, int fbHeight) {
  m_frameBufferWidth = fbWidth;
  m_frameBufferHeight = fbHeight;
  m_points = readPLY(filePath);
  initBuffers();
  initShaderProgram();
}
PointCloudMLS::~PointCloudMLS() {
  glDeleteTextures(1, &m_accCountTexture);
  glDeleteTextures(1, &m_indexTexture);
  glDeleteTextures(1, &m_debugTexture);
  glDeleteTextures(1, &m_debugDepthBuffer);

  glDeleteTextures(1, &m_positionTexture);
  glDeleteTextures(1, &m_viewposTexture);

  glDeleteProgram(m_clearProgram);
  glDeleteProgram(m_finalPassProgram);
  glDeleteProgram(m_copyProgram);

  glDeleteBuffers(1, &m_quadVbo);
  glDeleteVertexArrays(1, &m_quadVao);

  glDeleteFramebuffers(1, &m_fbo);
  glDeleteFramebuffers(1, &m_debugFbo);
}

void PointCloudMLS::initBuffers() {
  PointCloud::initBuffers();

  GLint maxArrayLayers;
  glGetIntegerv(GL_MAX_ARRAY_TEXTURE_LAYERS, &maxArrayLayers);
  m_numArrayLayers = std::min(256, maxArrayLayers);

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

  glGenFramebuffers(1, &m_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_viewposTexture, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, m_positionTexture, 0);
  auto complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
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
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindVertexArray(0);
}

std::string PointCloudMLS::getVertexShaderSource() const { return ACC_VERT_STR; }

std::string PointCloudMLS::getFragmentShaderSource() const { return ACC_FRAG_STR; }

void PointCloudMLS::initShaderProgram() {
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

void PointCloudMLS::setIterationVis(int iteration) {
  m_iterationVis = iteration;
  glUseProgram(m_finalPassProgram);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "iterationVis"), m_iterationVis);
  glUseProgram(0);
}

void PointCloudMLS::incrementIterationVis() {
  m_iterationVis = std::min(10, m_iterationVis + 1);
  glUseProgram(m_finalPassProgram);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "iterationVis"), m_iterationVis);
  glUseProgram(0);
}

void PointCloudMLS::decrementIterationVis() {
  m_iterationVis = std::max(0, m_iterationVis - 1);
  glUseProgram(m_finalPassProgram);
  glUniform1i(glGetUniformLocation(m_finalPassProgram, "iterationVis"), m_iterationVis);
  glUseProgram(0);
}

void PointCloudMLS::render(const glm::mat4 &modelview, const glm::mat4 &projection) {
  glEnable(GL_CULL_FACE);
  glDisable(GL_STENCIL_TEST);

  // ---------- IMAGE LOAD STORE CLEAR PASS--------------

  // clear all textures (this is faster than glClearTexImage)
  glUseProgram(m_clearProgram);
  glBindVertexArray(m_quadVao);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  // ----------- LAYER EXTRACTION PASS -------------------
  glEnable(GL_CULL_FACE);
  glUseProgram(m_program);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
  glClear(GL_COLOR_BUFFER_BIT);
  setUniformVariables(modelview, projection);
  auto anisotropicLoc = glGetUniformLocation(m_program, "anisotropic");
  glUniform1i(anisotropicLoc, g_anisotropic);
  auto scaleLoc = glGetUniformLocation(m_program, "scale");
  glUniform1f(scaleLoc, g_mlsScaleParam);
  glBindVertexArray(m_vao);

  glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, this->size());
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

  // ------------ INTERPOLATION PASS -----------------------
  glBindFramebuffer(GL_FRAMEBUFFER, m_debugFbo);
  glDisable(GL_DEPTH_TEST);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_vbo);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_positionTexture);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, m_viewposTexture);
  glUseProgram(m_finalPassProgram);
  auto modelviewLoc = glGetUniformLocation(m_finalPassProgram, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  anisotropicLoc = glGetUniformLocation(m_finalPassProgram, "anisotropic");
  scaleLoc = glGetUniformLocation(m_finalPassProgram, "scale");
  auto showNormalLoc = glGetUniformLocation(m_finalPassProgram, "showNormals");
  auto secondPassLoc = glGetUniformLocation(m_finalPassProgram, "secondPass");
  auto epsilonLoc = glGetUniformLocation(m_finalPassProgram, "EPS");
  glUniform1i(showNormalLoc, g_showNormals);
  glUniform1f(scaleLoc, g_mlsScaleParam);
  glUniform1i(anisotropicLoc, g_anisotropic);
  glUniform1i(secondPassLoc, g_mlsSecondPass);
  glUniform1f(epsilonLoc, g_mlsEpsilon);
  glBindVertexArray(m_quadVao);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  // ------------- Debug Copy ------------------------
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glUseProgram(m_copyProgram);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_debugTexture);
  glDrawArrays(GL_TRIANGLES, 0, 6);

  // Cleanup
  glDepthMask(GL_TRUE);
  glDisable(GL_CULL_FACE);
}

void PointCloudMLS::saveDepthToImage(const std::string &filename) {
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

void PointCloudMLS::saveColorToImage(const std::string &filename) {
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