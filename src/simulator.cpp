#include "simulator.h"

#include "globalstate.h"
#include "utils.h"

#include <glad/glad.h>
#include <glm/gtx/transform.hpp>

#include <cuda_runtime.h>
#include <glm/gtc/constants.hpp>
#include <iostream>

#include "lodepng.h"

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

  cudaMalloc(&m_devTexture, sizeof(glm::vec3) * WIDTH * HEIGHT);
  cudaMalloc(&m_devSmoothedTexture, sizeof(glm::vec3) * WIDTH * HEIGHT);
}

Simulator::~Simulator() {
  glDeleteBuffers(1, &m_fbo);
  glDeleteTextures(1, &m_depthTexture);
  cudaFree(m_devTexture);
  cudaFree(m_devSmoothedTexture);
}

std::vector<Point> Simulator::getPointsFromDirection(const std::unique_ptr<IRenderable> &obj,
                                                     const glm::mat4 &modelview) {

  // build realistic projection matrix based on camera parameters

  float depthImg[HEIGHT][WIDTH];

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
  glReadBuffer(GL_NONE);
  glReadPixels(0, 0, WIDTH, HEIGHT, GL_DEPTH_COMPONENT, GL_FLOAT, depthImg);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);

  std::vector<Point> points;

  // backprojection
  std::vector<glm::vec3> vPos(WIDTH * HEIGHT);
  std::vector<glm::vec3> vPosSmooth(WIDTH * HEIGHT);
  std::vector<glm::vec3> vNormal(WIDTH * HEIGHT);
  std::vector<float4> covariances1(WIDTH * HEIGHT);
  std::vector<float4> covariances2(WIDTH * HEIGHT);

  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      float x = static_cast<float>(j) + 0.5f;
      float y = static_cast<float>(i) + 0.5f;
      float d = depthImg[i][j];
      glm::vec3 ndcPos;
      ndcPos.x = (2.0f * x) / WIDTH - 1.0f;
      ndcPos.y = (2.0f * y) / HEIGHT - 1.0f;
      ndcPos.z = (2.0 * d - 1.0f);

      glm::vec4 clipPos;
      clipPos.w = projection[3][2] / (ndcPos.z - (projection[2][2] / projection[2][3]));
      clipPos.x = ndcPos.x * clipPos.w;
      clipPos.y = ndcPos.y * clipPos.w;
      clipPos.z = ndcPos.z * clipPos.w;

      auto viewPos = glm::inverse(projection) * clipPos;
      if (d <= 0 || d >= 1.0) {
        vPos.at(j * HEIGHT + i) = (glm::vec3(0));
      } else {
        vPos.at(j * HEIGHT + i) = (glm::vec3(viewPos));
      }
    }
  }

  // add noise
  std::default_random_engine generator;
  generator.seed(std::time(nullptr));

  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      auto v = vPos.at(j * HEIGHT + i);
      float z = std::max(glm::length(v), 0.8f);
      float sigma_L = (abs(z) / 528.0f) * 0.8f;
      float sigma_z = 0.0012f + 0.0019f * pow(abs(z) - 0.4f, 2);
      std::normal_distribution<float> distribution_L(0.0f, sigma_L);
      std::normal_distribution<float> distribution_z(0.0f, sigma_z);

      glm::mat3 sigma = glm::mat3(sigma_L, 0, 0, 0, sigma_L, 0, 0, 0, sigma_z);
      glm::mat3 V = glm::mat3(glm::lookAt(glm::vec3(0.0f, 0.0f, 0.0f), v, glm::vec3(0.0f, 0.0f, 1.0f)));

      sigma = sigma * sigma;

      sigma = glm::transpose(V) * sigma * V;
      sigma = glm::mat3(glm::inverse(modelview)) * sigma * glm::mat3(modelview);

      float minUncertainty = std::min(pow(sigma_L, 2), pow(sigma_z, 2));
      float maxUncertainty = std::max(pow(sigma_L, 2), pow(sigma_z, 2));

      float4 covariance1;
      float4 covariance2;
      covariance1.x = sigma[0][0];
      covariance1.y = sigma[1][1];
      covariance1.z = sigma[2][2];
      covariance2.x = sigma[0][1];
      covariance2.y = sigma[0][2];
      covariance2.z = sigma[1][2];

      covariance1.w = minUncertainty;
      covariance2.w = maxUncertainty;

      float nx = distribution_L(generator);
      float ny = distribution_L(generator);
      float nz = distribution_z(generator);

      covariances1.at(j * HEIGHT + i) = (covariance1);
      covariances2.at(j * HEIGHT + i) = (covariance2);

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        vPos.at(j * HEIGHT + i) == glm::vec3(0.0f);
        continue;
      }

      v.x = v.x + nx;
      v.y = v.y + ny;
      v.z = v.z + nz;

      vPos.at(j * HEIGHT + i) = v;
    }
  }

  checkCudaErrors(cudaMemcpy(m_devTexture, vPos.data(), sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyHostToDevice));
  launchBilateralFilter();
  float smoothImg[WIDTH][HEIGHT];
  checkCudaErrors(
      cudaMemcpy(vPosSmooth.data(), m_devSmoothedTexture, sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost));

  // normal estimation
  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      vNormal.at(j * HEIGHT + i) = glm::vec3(0.0f);

      if (i + 1 == HEIGHT || j + 1 == WIDTH)
        continue;
      auto v00 = vPosSmooth.at(j * HEIGHT + i);
      auto v01 = vPosSmooth.at((j + 1) * HEIGHT + i);
      auto v10 = vPosSmooth.at(j * HEIGHT + i + 1);

      bool valid00 = !glm::all(glm::equal(v00, glm::vec3(0)));
      bool valid01 = !glm::all(glm::equal(v01, glm::vec3(0)));
      bool valid10 = !glm::all(glm::equal(v10, glm::vec3(0)));

      if (valid00 && valid01 && valid10) {
        auto n = glm::cross(v01 - v00, v10 - v00);
        vNormal.at(j * HEIGHT + i) = glm::normalize(n);
      }
    }
  }

  // finally fill up points vector
  std::uniform_real_distribution<float> uniform(0, 1);
  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      if (i == 0 || i == HEIGHT - 1 || j == 0 || j == WIDTH - 1)
        continue;
      auto v = vPos.at(j * HEIGHT + i);

      auto length = glm::length(v);
      if (length <= NEAR || length >= FAR)
        continue;
      auto n = vNormal.at(j * HEIGHT + i);
      // n = glm::vec3(0.0, 0.0, 1.0);

      float meanFocal = (FX + FY) / 2.0f;

      float radius = glm::root_two<float>() * (abs(v.z) / meanFocal);
      float radius_n = radius;
      radius_n = radius_n / abs(n.z);
      radius = std::min(2.0f * radius, radius_n);

      // transform to world space
      auto Minv = glm::inverse(modelview);
      auto wp = Minv * glm::vec4(v, 1.0f);
      auto wn = glm::transpose(glm::inverse(Minv)) * glm::vec4(n, 0.0f);

      Point p;
      p.position = float4{wp.x, wp.y, wp.z, 1.0f};
      p.normal = float4{wn.x, wn.y, wn.z, 0.0f};
      p.confidence = 1;
      p.covariance1 = covariances1.at(j * HEIGHT + i);
      p.covariance2 = covariances2.at(j * HEIGHT + i);
      p.radius = radius;
      p.color = float4{uniform(generator), uniform(generator), uniform(generator), 1.0f};

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        continue;
      }
      if (n.x == 0 && n.y == 0 && n.z == 0) {
        continue;
      }

      points.push_back(p);
    }
  }
  return points;
}
} // namespace splatting
