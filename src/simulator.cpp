#include "simulator.h"

#include "utils.h"
#include "globalstate.h"

#include <glad/glad.h>

#include <iostream>

namespace splatting {

Simulator::Simulator() {
  glGenTextures(1, &m_depthTexture);
  glBindTexture(GL_TEXTURE_2D, m_depthTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, WIDTH, HEIGHT);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenFramebuffers(1, &m_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_depthTexture, 0);
  auto complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }

  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

Simulator::~Simulator() {
  glDeleteBuffers(1, &m_fbo);
  glDeleteTextures(1, &m_depthTexture);
}

std::vector<Point> Simulator::getPointsFromDirection(const std::unique_ptr<IRenderable> &obj,
                                                     const glm::mat4 &modelview) {

  // build realistic projection matrix based on camera parameters

  float depthImg[WIDTH][HEIGHT];

  glm::mat4 m(0.0f);
  m[0][0] = 2.0f * FX / WIDTH;
  m[0][1] = 0.0f;
  m[0][2] = 0.0f;
  m[0][3] = 0.0f;

  m[1][0] = 0.0f;
  m[1][1] = 2.0f * FY / HEIGHT;
  m[1][2] = 0.0f;
  m[1][3] = 0.0f;

  m[2][0] = 1.0f - 2.0f * CX / WIDTH;
  m[2][1] = 2.0f * CY / HEIGHT - 1.0f;
  m[2][2] = (FAR + NEAR) / (NEAR - FAR);
  m[2][3] = -1.0f;

  m[3][0] = 0.0f;
  m[3][1] = 0.0f;
  m[3][2] = 2.0f * FAR * NEAR / (NEAR - FAR);
  m[3][3] = 0.0f;

  auto projection = m;

  glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
  glClear(GL_DEPTH_BUFFER_BIT);
  glViewport(0, 0, WIDTH, HEIGHT);
  obj->render(modelview, projection);

  // extract depth map
  std::vector<float> depth_values;
  depth_values.resize(WIDTH * HEIGHT);
  glBindTexture(GL_TEXTURE_2D, m_depthTexture);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, depthImg);
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

  std::vector<Point> points;

  // linearize depth
  for (int i = 0; i < WIDTH; i++) {
    for (int j = 0; j < HEIGHT; j++) {
      float d = depthImg[i][j];
      if (d > 0.0f && d < 1.0f) {
        d = (2.0f * d) - 1.0f;
        d = (2.0f * NEAR * FAR) / (FAR + NEAR - (d * (FAR - NEAR)));
      } else {
        d = 0.0f;
      }
      depthImg[i][j] = d;
    }
  }

  // backprojection
  float maxD = 0;
  for (int i = 0; i < WIDTH; i++) {
    for (int j = 0; j < HEIGHT; j++) {
      float x = static_cast<float>(i);
      float y = static_cast<float>(j);
      float d = depthImg[i][j];

      glm::vec4 vPos = glm::vec4(d * (x - CX) / FX, d * (y - CY) / FY, d, 1.0f);

      maxD = std::max(abs(vPos.z), maxD);
    }
  }

  std::cout << maxD << std::endl;

  return points;
}
} // namespace splatting
