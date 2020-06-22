#include "pointcloudcuda.h"

#include <cuda_gl_interop.h>

#include "utils.h"

#include "copy.frag.h"
#include "fullscreenquad.vert.h"

namespace splatting {
PointCloudCUDA::PointCloudCUDA(int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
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

PointCloudCUDA::PointCloudCUDA(const std::vector<Point> &points, int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = points;

  initBuffers();
  initShaderProgram();
}

PointCloudCUDA::PointCloudCUDA(const std::string &filePath, int fbWidth, int fbHeight)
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

  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight, 0, GL_RGBA, GL_FLOAT, nullptr);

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

  checkCudaErrors(cudaGraphicsGLRegisterImage(&m_colorTextureResource, m_colorAccTexture, GL_TEXTURE_2D,
                                              cudaGraphicsRegisterFlagsSurfaceLoadStore));

  checkCudaErrors(cudaGraphicsMapResources(1, &m_colorTextureResource));

  checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&m_colorArray, m_colorTextureResource, 0, 0));

  // init point cloud on gpu
  checkCudaErrors(cudaMalloc(&m_devPtr, this->size() * sizeof(Point)));
  checkCudaErrors(cudaMemcpy(m_devPtr, m_points.data(), m_points.size() * sizeof(Point), cudaMemcpyHostToDevice));

  cudaGraphicsUnmapResources(1, &m_colorTextureResource);
}

std::string PointCloudCUDA::getVertexShaderSource() const { return FULLSCREENQUAD_VERT_STR; }

std::string PointCloudCUDA::getFragmentShaderSource() const { return COPY_FRAG_STR; }

void PointCloudCUDA::render(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  testDrawToScreen(modelview, projection);
  glUseProgram(m_program);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, m_colorAccTexture);
  glUniform1i(glGetUniformLocation(m_program, "colorTexture"), 0);
  glBindVertexArray(m_quadVao);

  glDrawArrays(GL_TRIANGLES, 0, 6);
}
} // namespace splatting