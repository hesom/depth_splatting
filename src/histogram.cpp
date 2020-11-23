#include <stdexcept>
#include <vector>
#include <numeric>

#define TINYCOLORMAP_WITH_GLM
#include <tinycolormap.hpp>

#include "histogram.h"
#include "globalstate.h"

#include "diff.frag.h"
#include "fullscreenquad.vert.h"

#include "utils.h"

#include <cuda_gl_interop.h>
namespace splatting {

Histogram::Histogram(int fbWidth, int fbHeight, int binCount) : m_fbWidth(fbWidth), m_fbHeight(fbHeight), 
      m_binCount(binCount), m_dynamicLimits(true), m_customLowerLimit(0), m_customUpperLimit(1) {
  m_bins.reserve(binCount);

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

  setupCuda();
}

Histogram::~Histogram() {
  glDeleteFramebuffers(1, &m_fbo1);
  glDeleteFramebuffers(1, &m_fbo2);

  glDeleteTextures(1, &m_colorTex1);
  glDeleteTextures(1, &m_colorTex2);

  glDeleteRenderbuffers(1, &m_depthBuffer1);
  glDeleteRenderbuffers(1, &m_depthBuffer2);

  cudaGraphicsUnregisterResource(m_cudaTex1);
  cudaGraphicsUnregisterResource(m_cudaTex2);

  cudaFree(m_invalidPixelCountBuffer);
  cudaFree(m_errorBuffer);
  cudaFree(m_distributionBuffer);
}

void Histogram::beginRenderRef() {
  m_origTarget = g_renderTarget;
  g_renderTarget = m_fbo1;
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo1);
  glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
}

void Histogram::endRenderRef() { g_renderTarget = m_origTarget; }

void Histogram::beginRenderComp() {
  m_origTarget = g_renderTarget;
  g_renderTarget = m_fbo2;
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo2);
  glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
}

void Histogram::endRenderComp() { g_renderTarget = m_origTarget; }

const std::vector<unsigned int>& Histogram::getAbsoluteValues() {
    return m_bins;
}

std::vector<float> Histogram::getRelativeValues() {
    std::vector<float> relative = std::vector<float>(m_bins.size());
    int size = std::accumulate(m_bins.begin(), m_bins.end(), decltype(m_bins)::value_type(0));
    std::transform(m_bins.begin(), m_bins.end(), relative.begin(), [size](int c)->float{ return c/(float)size; });
    return relative;
}

float Histogram::getLowerLimit() {
  return m_dynamicLimits?m_customLowerLimit:m_lowerLimit;
}

float Histogram::getUpperLimit() {
  return m_dynamicLimits?m_customUpperLimit:m_upperLimit;
}

int Histogram::getBinCount() {
  return m_binCount;
}

void Histogram::useDynamicLimits(bool dynamicLimits) {
  m_dynamicLimits = dynamicLimits;
}

bool Histogram::usesDynamicLimits() {
  return m_dynamicLimits;
}

void Histogram::setLowerLimit(float lowerLimit) {
  m_customLowerLimit = lowerLimit;
}

void Histogram::setUpperLimit(float upperLimit) {
  m_customUpperLimit = upperLimit;
}

} 
// namespace splatting