#pragma once

#include <vector>

#include <glad/glad.h>
#include <cuda_runtime.h>

namespace splatting {
class Histogram {
private:
  GLuint m_origTarget;
  GLuint m_fbo1;
  GLuint m_fbo2;

  GLuint m_colorTex1;
  GLuint m_colorTex2;
  GLuint m_depthBuffer1;
  GLuint m_depthBuffer2;

  int m_fbWidth;
  int m_fbHeight;

  float* m_errorBuffer;
  unsigned int* m_distributionBuffer;
  unsigned int* m_invalidPixelCountBuffer;
  cudaArray_t m_cudaArray1;
  cudaArray_t m_cudaArray2;
  cudaGraphicsResource_t m_cudaTex1;
  cudaGraphicsResource_t m_cudaTex2;

  unsigned int m_binCount;
  std::vector<unsigned int> m_bins;
  float m_lowerLimit;
  float m_customLowerLimit;
  float m_upperLimit;
  float m_customUpperLimit;
  bool m_dynamicLimits;

  void setupCuda();

public:
  Histogram(int fbWidth, int fbHeight, int binCount);
  ~Histogram();

  void beginRenderRef();
  void endRenderRef();

  void beginRenderComp();
  void endRenderComp();

  void compute();
  const std::vector<unsigned int>& getAbsoluteValues();
  std::vector<float> getRelativeValues();
  void useDynamicLimits(bool dynamicLimits);
  bool usesDynamicLimits();
  void setLowerLimit(float lowerLimit);
  float getLowerLimit();
  void setUpperLimit(float upperLimit);
  float getUpperLimit();
  int getBinCount();
};
} // namespace splatting