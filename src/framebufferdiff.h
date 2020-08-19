#pragma once

#include <glad/glad.h>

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

public:
  FrameBufferDifferenceRenderer(int fbWidth, int fbHeight);
  ~FrameBufferDifferenceRenderer();

  void beginRenderRef();
  void endRenderRef();

  void beginRenderComp();
  void endRenderComp();

  void render();
};
} // namespace splatting
