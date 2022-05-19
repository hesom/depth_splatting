#include <stdexcept>
#include <vector>

#define TINYCOLORMAP_WITH_GLM
#include <tinycolormap.hpp>

#include "framebufferdiff.h"
#include "globalstate.h"

#include "diff.frag.h"
#include "fullscreenquad.vert.h"

#include "utils.h"

#include <cuda_gl_interop.h>
namespace splatting {

FrameBufferDifferenceRenderer::FrameBufferDifferenceRenderer(int fbWidth, int fbHeight)
    : m_fbWidth(fbWidth), m_fbHeight(fbHeight) {
  glGenVertexArrays(1, &m_vao);
  glBindVertexArray(m_vao);
  glGenBuffers(1, &m_vbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
  float quadVertices[] = {// positions   // texCoords
                          -1.0f, 1.0f, 0.0f, 1.0f, -1.0f, -1.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f, 0.0f,

                          -1.0f, 1.0f, 0.0f, 1.0f, 1.0f,  -1.0f, 1.0f, 0.0f, 1.0f, 1.0f,  1.0f, 1.0f};
  glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), &quadVertices, GL_STATIC_DRAW);
  glEnableVertexAttribArray(0);
  glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(1);
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)(2 * sizeof(float)));

  glGenTextures(1, &m_colorTex1);
  glBindTexture(GL_TEXTURE_2D, m_colorTex1);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_fbWidth, m_fbHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_colorTex2);
  glBindTexture(GL_TEXTURE_2D, m_colorTex2);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_fbWidth, m_fbHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glBindTexture(GL_TEXTURE_2D, 0);

  // generate colormap
  std::vector<float> cmap;
  const int numSamples = 1000;
  for (int i = 0; i < numSamples; i++) {
    auto color =
        tinycolormap::GetColor(double(i) / double(numSamples), tinycolormap::ColormapType::Viridis).ConvertToGLM();
    cmap.push_back(color.r);
    cmap.push_back(color.g);
    cmap.push_back(color.b);
  }

  glGenTextures(1, &m_cmapTex);
  glBindTexture(GL_TEXTURE_1D, m_cmapTex);
  glTexImage1D(GL_TEXTURE_1D, 0, GL_RGB32F, cmap.size() / 3, 0, GL_RGB, GL_FLOAT, cmap.data());
  glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);

  glGenRenderbuffers(1, &m_depthBuffer1);
  glBindRenderbuffer(GL_RENDERBUFFER, m_depthBuffer1);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, m_fbWidth, m_fbHeight);

  glGenRenderbuffers(1, &m_depthBuffer2);
  glBindRenderbuffer(GL_RENDERBUFFER, m_depthBuffer2);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, m_fbWidth, m_fbHeight);

  glGenFramebuffers(1, &m_fbo1);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo1);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorTex1, 0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, m_depthBuffer1);

  auto complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }

  glGenFramebuffers(1, &m_fbo2);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo2);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorTex2, 0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, m_depthBuffer2);

  complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }

  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

  auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
  auto vertexSourceStr = std::string(FULLSCREENQUAD_VERT_STR);
  const char *vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  auto fragmentSourceStr = std::string(DIFF_FRAG_STR);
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

  glUseProgram(m_program);

  auto refTexLocation = glGetUniformLocation(m_program, "refTex");
  auto compTexLocation = glGetUniformLocation(m_program, "compTex");
  auto cmapTexLocation = glGetUniformLocation(m_program, "cmapTex");
  auto widthLocation = glGetUniformLocation(m_program, "viewportWidth");
  auto heightLocation = glGetUniformLocation(m_program, "viewportHeight");

  glUniform1i(refTexLocation, 0);
  glUniform1i(compTexLocation, 1);
  glUniform1i(cmapTexLocation, 2);
  glUniform1i(widthLocation, m_fbWidth);
  glUniform1i(heightLocation, m_fbHeight);

  glUseProgram(0);

  setupCuda();
}

FrameBufferDifferenceRenderer::~FrameBufferDifferenceRenderer() {
  glDeleteFramebuffers(1, &m_fbo1);
  glDeleteFramebuffers(1, &m_fbo2);

  glDeleteTextures(1, &m_colorTex1);
  glDeleteTextures(1, &m_colorTex2);

  glDeleteRenderbuffers(1, &m_depthBuffer1);
  glDeleteRenderbuffers(1, &m_depthBuffer2);

  glDeleteBuffers(1, &m_vbo);

  glDeleteVertexArrays(1, &m_vao);

  glDeleteProgram(m_program);

  cudaGraphicsUnregisterResource(m_cudaTex1);
  cudaGraphicsUnregisterResource(m_cudaTex2);

  //cudaFreeArray(m_cudaArray1);
  //cudaFreeArray(m_cudaArray2);
  cudaFree(m_deviceBuffer);
  cudaFree(m_deviceMask);
}

void FrameBufferDifferenceRenderer::beginRenderRef() {
  m_origTarget = g_renderTarget;
  g_renderTarget = m_fbo1;
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo1);
  glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
}

void FrameBufferDifferenceRenderer::endRenderRef() { g_renderTarget = m_origTarget; }

void FrameBufferDifferenceRenderer::beginRenderComp() {
  m_origTarget = g_renderTarget;
  g_renderTarget = m_fbo2;
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo2);
  glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
}

void FrameBufferDifferenceRenderer::endRenderComp() { g_renderTarget = m_origTarget; }

void FrameBufferDifferenceRenderer::render() {
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

  glDisable(GL_DEPTH_TEST);
  glDisable(GL_CULL_FACE);
  glUseProgram(m_program);
  auto normalDiffLoc = glGetUniformLocation(m_program, "normalDiff");
  glUniform1i(normalDiffLoc, g_showNormals);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_colorTex1);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, m_colorTex2);
  glActiveTexture(GL_TEXTURE2);
  glBindTexture(GL_TEXTURE_1D, m_cmapTex);

  glBindVertexArray(m_vao);
  glDrawArrays(GL_TRIANGLES, 0, 6);
}

} // namespace splatting