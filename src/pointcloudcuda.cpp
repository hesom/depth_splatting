#include "pointcloudcuda.h"

#include <cuda_gl_interop.h>

#include "utils.h"

namespace splatting {
PointCloudCUDA::PointCloudCUDA(int fbWidth, int fbHeight)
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

PointCloudCUDA::PointCloudCUDA(const std::vector<Point> &points, int fbWidth,
                               int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = points;

  initBuffers();
  initShaderProgram();
}

PointCloudCUDA::PointCloudCUDA(const std::string &filePath, int fbWidth,
                               int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = readPLY(filePath);
  initBuffers();
  initShaderProgram();
}

PointCloudCUDA::~PointCloudCUDA() {
  glDeleteTextures(1, &m_colorAccTexture);
  glDeleteTextures(1, &m_depthAccTexture);
  glDeleteTextures(1, &m_accCountTexture);
}

void PointCloudCUDA::initBuffers() {
  glGenTextures(1, &m_colorAccTexture);
  glBindTexture(GL_TEXTURE_2D, m_colorAccTexture);

  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, m_frameBufferWidth,
               m_frameBufferHeight, 0, GL_RGBA, GL_FLOAT, nullptr);

  glBindTexture(GL_TEXTURE_2D, 0);

  checkCudaErrors(cudaGraphicsGLRegisterImage(
      &m_colorTextureResource, m_colorAccTexture, GL_TEXTURE_2D,
      cudaGraphicsRegisterFlagsSurfaceLoadStore));

  cudaGraphicsMapResources(1, &m_colorTextureResource);

  checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(
      &m_colorArray, m_colorTextureResource, 0, 0));
}

void PointCloudCUDA::render(const glm::mat4 &modelview,
                            const glm::mat4 &projection) const {}
} // namespace splatting