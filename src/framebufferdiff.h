#pragma once

#include <glad/glad.h>
#include <cuda_runtime.h>

namespace splatting {
class FrameBufferDifferenceRenderer {
private:
  GLuint m_origTarget;
  GLuint m_fbo1;
  GLuint m_fbo2;

  GLuint m_colorTex1;
  GLuint m_colorTex2;
  GLuint m_depthBuffer1;
  GLuint m_depthBuffer2;

  GLuint m_cmapTex;

  GLuint m_vbo;
  GLuint m_vao;

  GLuint m_program;

  int m_fbWidth;
  int m_fbHeight;

  cudaGraphicsResource_t m_cudaTex1;
  cudaGraphicsResource_t m_cudaTex2;

  cudaArray_t m_cudaArray1;
  cudaArray_t m_cudaArray2;

  float* m_deviceBuffer;
  int* m_deviceMask;

  enum class ErrorType {
    MSE,
    MAE
  };

  void setupCuda();
  float launchErrorKernel(ErrorType e);

public:
  FrameBufferDifferenceRenderer(int fbWidth, int fbHeight);
  ~FrameBufferDifferenceRenderer();

  void beginRenderRef();
  void endRenderRef();

  void beginRenderComp();
  void endRenderComp();

  void render();

  float computeRMSE();
  float computeMSE();
  float computeMAE();
};
} // namespace splatting
