#include "simulator.h"

#include "globalstate.h"
#include "utils.h"

#define GLM_FORCE_RADIANS
#include <glad/glad.h>
#include <glm/gtx/transform.hpp>

#include <ctime>
#include <cuda_runtime.h>
#include <glm/gtc/constants.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/gtx/transform.hpp>
#include <iostream>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"


#include "lodepng.h"

namespace splatting {

// helper struct
struct LocalCoordinateSystem {
  glm::vec3 e1;
  glm::vec3 e2;
  glm::vec3 e3;
};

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
  cudaMalloc(&m_devNormalTexture, sizeof(glm::vec3) * WIDTH * HEIGHT);
  cudaMalloc(&m_devCurvatureTexture, sizeof(glm::vec2) * WIDTH * HEIGHT);
  cudaMalloc(&m_devDirectionTexture, sizeof(glm::vec3) * WIDTH * HEIGHT);
  cudaMalloc(&m_devNormalSmoothedTexture, sizeof(glm::vec3) * WIDTH * HEIGHT);
  cudaMalloc(&m_devEdgeTexture, sizeof(float) * WIDTH * HEIGHT);
  cudaMalloc(&m_devGradMagTexture, sizeof(float) * WIDTH * HEIGHT);
  cudaMalloc(&m_devGradSlopeTexture, sizeof(float) * WIDTH * HEIGHT);
}

Simulator::~Simulator() {
  glDeleteBuffers(1, &m_fbo);
  glDeleteTextures(1, &m_depthTexture);
  cudaFree(m_devTexture);
  cudaFree(m_devSmoothedTexture);
  cudaFree(m_devNormalTexture);
  cudaFree(m_devCurvatureTexture);
  cudaFree(m_devDirectionTexture);
  cudaFree(m_devNormalSmoothedTexture);
  cudaFree(m_devEdgeTexture);
  cudaFree(m_devGradMagTexture);
  cudaFree(m_devGradSlopeTexture);
}

std::vector<Point> Simulator::getPointsFromDirection(const std::unique_ptr<IRenderable> &obj,
                                                     const glm::mat4 &modelview, const float noiseMultiplicator, const SimulatorNoiseInfo &noiseInfo) {

// build realistic projection matrix based on camera parameters
#pragma omp declare reduction (merge : std::vector<std::pair<Point, Point>> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction (merge2 : std::vector<Point> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction (merge3 : std::vector<glm::vec3> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
  float *depthImg = new float[WIDTH * HEIGHT];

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
  std::vector<glm::vec3> vNormalSmooth(WIDTH * HEIGHT);
  std::vector<float4> covariances1(WIDTH * HEIGHT);
  std::vector<float4> covariances2(WIDTH * HEIGHT);
  std::vector<float> gradIntensity(WIDTH * HEIGHT);
  std::vector<float> gradSlope(WIDTH * HEIGHT);


#pragma omp parallel for
  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      float x = static_cast<float>(j) + 0.5f;
      float y = static_cast<float>(i) + 0.5f;
      float d = depthImg[i * WIDTH + j];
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
      if (d <= 0 || d >= 1.0 || abs(viewPos.z) < 0.8f) {
        vPos.at(j * HEIGHT + i) = (glm::vec3(0));
      } else {
        vPos.at(j * HEIGHT + i) = (glm::vec3(viewPos));
      }
    }
  }

  // first normal estimation
#pragma omp parallel for
  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      vNormal.at(j * HEIGHT + i) = glm::vec3(0.0f);

      if (i + 1 == HEIGHT || j + 1 == WIDTH)
        continue;
      auto v00 = vPos.at(j * HEIGHT + i);
      auto v01 = vPos.at((j + 1) * HEIGHT + i);
      auto v10 = vPos.at(j * HEIGHT + i + 1);

      bool valid00 = !glm::all(glm::equal(v00, glm::vec3(0)));
      bool valid01 = !glm::all(glm::equal(v01, glm::vec3(0)));
      bool valid10 = !glm::all(glm::equal(v10, glm::vec3(0)));

      if (valid00 && valid01 && valid10) {
        auto n = glm::cross(v01 - v00, v10 - v00);
        vNormal.at(j * HEIGHT + i) = glm::normalize(n);
      } else {
        vNormal.at(j * HEIGHT + i) = glm::vec3(0.0f);
      }
    }
  }

  std::vector<glm::vec3> vPosClean(vPos);
  std::vector<glm::vec3> vNormalClean(vNormal);

  std::vector<LocalCoordinateSystem> sigmaSystems(WIDTH * HEIGHT);

  // add noise
  std::default_random_engine generator;
  generator.seed(std::time(nullptr));
  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      auto v = vPos.at(j * HEIGHT + i);
      auto n = vNormal.at(j * HEIGHT + i);

      float theta = glm::acos(glm::dot(-glm::normalize(v), glm::normalize(n)));

      if(glm::isnan(theta) || glm::isinf(theta) || glm::degrees(theta) > 89.0f){
        vPos.at(j*HEIGHT + i) = glm::vec3(0);
        vNormal.at(j*HEIGHT + i) = glm::vec3(0);
        continue;
      }

      float z = std::max(glm::length(v), 0.8f);
      z = -v.z;
      
      float meanFocal = (FX + FY) / 2.0f;

      float radius = glm::root_two<float>() * (abs(v.z) / meanFocal);
      //float radius_n = radius;
      //radius_n = radius_n / abs(n.z);
      //radius = std::min(2.0f * radius, radius_n);

      float sigma_L = radius; //* (0.8f + 0.035f * theta / (glm::half_pi<float>() - theta));

      // float sigma_z = 3.5 - 0.5*z + 0.3*z*z + 0.1*glm::pow(z, 3.0/2.0); // *((theta*theta)/pow(glm::half_pi<float>() - theta, 2));
      // float sigma_z = 3.5 - 0.5*z + 0.3*z*z + 0.1*glm::pow(z, 3.0/2.0); // *((theta*theta)/pow(glm::half_pi<float>() - theta, 2));
      float sigma_z = z*z;
      sigma_z /= 1000.0;

      sigma_z *= noiseMultiplicator;
      //sigma_z = glm::min(sigma_z, 0.1f);
      std::normal_distribution<float> distribution_L(0.0f, sigma_L);
      std::normal_distribution<float> distribution_z(0.0f, sigma_z);

      glm::mat3 sigma = glm::mat3(sigma_L, 0, 0, 0, sigma_L, 0, 0, 0, sigma_z);
      glm::mat3 V = glm::mat3(glm::lookAt(glm::vec3(0.0f, 0.0f, 0.0f), v, glm::vec3(0.0f, 1.0f, 0.0f)));

      LocalCoordinateSystem F;
      // Direction of e1 and e2 (x, y direction) does not really matter, since the ellipsoid is a circle when projected
      // to that plane
      F.e3 = glm::normalize(v);
      F.e1 = glm::vec3(1.0f, 0.0f, 0.0f);
      F.e2 = glm::normalize(glm::cross(F.e3, F.e1));
      F.e1 = glm::normalize(F.e1 - glm::dot(F.e3, F.e1) * F.e3);
      F.e2 = F.e2 - glm::dot(F.e3, F.e2) * F.e3 - glm::dot(F.e1, F.e2) * F.e1;

      sigmaSystems.at(j * HEIGHT + i) = F;

      V = glm::transpose(glm::mat3(F.e1, F.e2, F.e3));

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

      // covariance1 = float4{minUncertainty, minUncertainty, minUncertainty, 0};
      // covariance2 = float4{0, 0, 0, 0};

      covariance1.w = minUncertainty;
      covariance2.w = maxUncertainty;

      float nx = distribution_L(generator);
      float ny = distribution_L(generator);
      float nz = distribution_z(generator);

      covariances1.at(j * HEIGHT + i) = (covariance1);
      covariances2.at(j * HEIGHT + i) = (covariance2);

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        vPos.at(j * HEIGHT + i) = glm::vec3(0.0f);
        continue;
      }

      if (n.x == 0 && n.y == 0 && n.z == 0) {
        vPos.at(j * HEIGHT + i) = glm::vec3(0.0f);
        continue;
      }

      //v.x = v.x + nx;
      //v.y = v.y + ny;
      v.z = v.z + nz;

      vPos.at(j * HEIGHT + i) = v;
    }
  }

  // edge detection
  checkCudaErrors(cudaMemcpy(m_devTexture, vPos.data(), sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyHostToDevice));

  launchEdgeDetectionKernel(m_devTexture, m_devGradMagTexture, m_devGradSlopeTexture, WIDTH, HEIGHT, 0.5f);
  checkCudaErrors(    
      cudaMemcpy(gradIntensity.data(), m_devGradMagTexture, sizeof(float) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost));
  checkCudaErrors(    
      cudaMemcpy(gradSlope.data(), m_devGradSlopeTexture, sizeof(float) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost));

  launchBilateralFilter(m_devTexture, m_devSmoothedTexture, WIDTH, HEIGHT, 0.05f, 0.2f);
  checkCudaErrors(
      cudaMemcpy(vPosSmooth.data(), m_devSmoothedTexture, sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost));

// normal estimation
#pragma omp parallel for
  for (int i = 0; i < HEIGHT; i++) {
    for (int j = 0; j < WIDTH; j++) {
      vNormal.at(j * HEIGHT + i) = glm::vec3(0.0f);

      if (i + 1 == HEIGHT || j + 1 == WIDTH)
        continue;

      if (i == 0 || j == 0)
        continue;

      auto v11 = vPosSmooth.at(j * HEIGHT + i);
      auto v12 = vPosSmooth.at((j + 1) * HEIGHT + i);
      auto v21 = vPosSmooth.at(j * HEIGHT + i + 1);
      auto v10 = vPosSmooth.at((j - 1) * HEIGHT + i);
      auto v01 = vPosSmooth.at(j * HEIGHT + (i - 1));

      bool valid11 = !glm::all(glm::equal(v11, glm::vec3(0)));
      bool valid12 = !glm::all(glm::equal(v12, glm::vec3(0)));
      bool valid21 = !glm::all(glm::equal(v21, glm::vec3(0)));
      bool valid10 = !glm::all(glm::equal(v21, glm::vec3(0)));
      bool valid01 = !glm::all(glm::equal(v21, glm::vec3(0)));

      if (valid11 && valid12 && valid21 && valid10 && valid01) {

        float maxDist =
            std::max({glm::length(v11 - v12), glm::length(v11 - v21), glm::length(v11 - v10), glm::length(v11 - v01)});
        // if(maxDist > 0.01f) continue;
        auto n = glm::normalize(glm::cross(v12 - v10, v21 - v01));
        if (glm::dot(v11, n) > 0.0f) {
          n = -n;
        }

        if (glm::degrees(abs(glm::acos(glm::dot(-glm::normalize(v11), n)))) > 70.0f)
          continue;
        // if (glm::degrees(abs(glm::acos(glm::dot(glm::vec3(0.0f, 0.0f, 1.0f), n)))) > 80.0f)
        //   continue;
        if (!glm::any(glm::isnan(n)) && !glm::any(glm::isnan(n))) {
          vNormal.at(j * HEIGHT + i) = glm::normalize(n);
        }
      }
    }
  }

  // smooth normals
  checkCudaErrors(
      cudaMemcpy(m_devTexture, vPosSmooth.data(), sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyHostToDevice));
  checkCudaErrors(
      cudaMemcpy(m_devNormalTexture, vNormal.data(), sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyHostToDevice));
  launchBilateralNormalFilter(m_devSmoothedTexture, m_devNormalTexture, m_devNormalSmoothedTexture, WIDTH, HEIGHT, 0.005f,
                              10.0f);
  checkCudaErrors(
      cudaMemcpy(vNormalSmooth.data(), m_devNormalSmoothedTexture, sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost));

  // compute curvature
  std::vector<glm::vec2> curvatures(WIDTH * HEIGHT);
  std::vector<glm::vec3> directions(WIDTH * HEIGHT);
  checkCudaErrors(
      cudaMemcpy(m_devTexture, vPosSmooth.data(), sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyHostToDevice));
  launchCurvatureKernel(m_devTexture, m_devNormalSmoothedTexture, m_devCurvatureTexture, m_devDirectionTexture, WIDTH, HEIGHT,
                        20.0f, 20.0f);
  checkCudaErrors(
      cudaMemcpy(curvatures.data(), m_devCurvatureTexture, sizeof(glm::vec2) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost));
  checkCudaErrors(
      cudaMemcpy(directions.data(), m_devDirectionTexture, sizeof(glm::vec3) * WIDTH * HEIGHT, cudaMemcpyDeviceToHost));

  // auto [curvatures, directions] = computeCurvatureCPU(vPosSmooth, vNormal, WIDTH, HEIGHT, 20, 20.0f);

  // for (const auto &curv : curvatures) {
  //   if (!glm::length(curv) == 0 && !glm::isnan(curv.x) && !glm::isnan(curv.y)) {
  //     std::cout << curv.x << ", " << curv.y << std::endl;
  //   }
  // }
  float minCurv2 = 999999999999.0f;
  float maxCurv2 = 0.0f;
  float minAngle = 999999999999.0f;
  float maxAngle = 0.0f;
  // finally fill up points vector
  std::uniform_real_distribution<float> uniform(0, 1);
  for (int i = 0; i < HEIGHT; i++) {
    if (i == 0 || i == HEIGHT - 1)
      continue;
    for (int j = 0; j < WIDTH; j++) {
      if (j == 0 || j == WIDTH - 1)
        continue;
      auto v = vPos.at(j * HEIGHT + i);

      auto length = glm::length(v);
      if (length <= NEAR || length >= FAR)
        continue;
      auto n = vNormalSmooth.at(j * HEIGHT + i);
      if(n.x == 0 && n.y == 0 && n.z == 0){
        continue;
      }
      // n = glm::vec3(0.0, 0.0, 1.0);
      auto curvature = curvatures.at(j * HEIGHT + i);

      float meanFocal = (FX + FY) / 2.0f;

      float radius = glm::root_two<float>() * (abs(v.z) / meanFocal);
      float radius_n = radius;
      radius_n = radius_n / abs(n.z);
      radius = std::min(2.0f * radius, radius_n);

      auto angle_to_viewdir = glm::degrees(glm::acos(glm::dot(glm::vec3(0.0f, 0.0f, 1.0f), n)));
      minAngle = std::min(angle_to_viewdir, minAngle);
      maxAngle = std::max(angle_to_viewdir, maxAngle);
      auto linear_scale_transfer_function = 0.0f + angle_to_viewdir / 75.0f;
      auto gamma = 0.02f;
      auto radius_scale = glm::clamp(glm::pow(linear_scale_transfer_function, gamma), 0.0f, 1.0f);
      radius *= radius_scale;
      if(radius == 0.0f) continue;

      // transform to world space
      auto Minv = glm::inverse(modelview);
      auto cov1 = covariances1.at(j * HEIGHT + i);
      auto cov2 = covariances2.at(j * HEIGHT + i);
      auto minUncertainty = cov1.w;
      auto maxUncertainty = cov2.w;
      glm::mat3 sigma = glm::mat3(cov1.x, cov2.x, cov2.y, cov2.x, cov1.y, cov2.z, cov2.y, cov2.z, cov1.z);
      sigma = glm::mat3(modelview) * sigma * glm::inverse(glm::mat3(modelview));
      auto F1 = sigmaSystems.at(j * HEIGHT + i);
      LocalCoordinateSystem F2;
      auto principalDirection = directions.at(j * HEIGHT + i);
      F2.e1 = glm::normalize(principalDirection);
      F2.e3 = glm::normalize(n);
      F2.e2 = glm::normalize(glm::cross(F2.e3, F2.e1));

      // both matrices are orthogonal
      glm::mat3 F1_to_V = glm::mat3(F1.e1, F1.e2, F1.e3);
      glm::mat3 F2_to_V = glm::mat3(F2.e3, F2.e2, F2.e1);
      auto V_to_F1 = glm::transpose(F1_to_V);
      auto V_to_F2 = glm::transpose(F2_to_V);
      glm::mat3 F1_to_F2 = V_to_F2 * F1_to_V; // matrix that rotates vectors in frame F1 to frame F2

      auto sigmaF1 = V_to_F1 * sigma * F1_to_V;

      // auto [axis, angle] = matToAxisAngle(F1_to_F2);
      // if (glm::any(glm::isnan(axis)) || glm::isnan(angle))
      //   continue;

      const float maxCurv = 1000.0f;
      const float minCurv = 1.0f;
      float meanCurvature = 0.5 * (abs(curvature.x) + abs(curvature.y));
      float weight = glm::smoothstep(0.0f, maxCurv, meanCurvature);
      float one_minus_weight = 1.0f - weight;

      float kappa1 = abs(curvature.x);
      float kappa2 = abs(curvature.y);
      minCurv2 = std::min({kappa1, kappa2, minCurv2});
      maxCurv2 = std::max({kappa1, kappa2, maxCurv2});

      kappa1 = std::min(kappa1, 100.0f);
      kappa2 = std::min(kappa2, 100.0f);
      kappa1 = std::max(kappa1, 1.0f);
      kappa2 = std::max(kappa2, 1.0f);

      // clang-format off
      glm::mat3 scale = glm::mat3(
        10000.0f, 0.0f, 0.0f,
        0.0f, kappa2, 0.0f,
        0.0f, 0.0f, kappa1
      );
      scale = glm::inverse(scale);
      scale /= 1000.0f;
      // clang-format on
      scale = F2_to_V * scale * V_to_F2;

      // float alpha = glm::mix(0.0f, angle, weight);

      // glm::mat3 R = glm::rotate(alpha, axis);
      // auto sigmaHybrid = R * sigmaF1 * glm::transpose(R);

      // sigma = F1_to_V * sigmaHybrid * V_to_F1;
      // sigma = weight * scale + one_minus_weight * sigma;

      float f = glm::clamp(glm::exp(glm::clamp(meanCurvature, 0.0f, 1000.0f)), 0.0f, 20.0f);

      // clang-format off
      glm::mat3 scale2 = glm::mat3(
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, f
      );
      // clang-format on
      scale2 = F1_to_V * scale2 * V_to_F1;

      // sigma = scale * sigma;

      if (noiseInfo.cameraUncertainty) {
        glm::vec3 scale;
        glm::quat rotation;
        glm::vec3 translation;
        glm::vec3 skew;
        glm::vec4 perspective;
        glm::decompose(modelview, scale, rotation, translation, skew, perspective);

        auto rot = glm::toMat4(rotation);

        std::normal_distribution<float> distribution_t(0.0f, noiseInfo.positionNoiseSigma);
        std::normal_distribution<float> distribution_r(0.0f, noiseInfo.rotationNoiseSigma);

        float noiseTransX = distribution_t(generator);
        float noiseTransY = distribution_t(generator);
        float noiseTransZ = distribution_t(generator);

        float alpha = distribution_r(generator);
        float beta = distribution_r(generator);
        float gamma = distribution_r(generator);

        rot = glm::rotate(rot, alpha, glm::vec3(1.0f, 0.0f, 0.0f));
        rot = glm::rotate(rot, beta, glm::vec3(0.0f, 1.0f, 0.0f));
        rot = glm::rotate(rot, gamma, glm::vec3(0.0f, 0.0f, 1.0f));

        float sigmaPos = noiseInfo.positionNoiseSigma;
        float sigmaRot = noiseInfo.rotationNoiseSigma;

        glm::mat3 posSigma =
            glm::mat3(pow(sigmaPos, 2), 0.0f, 0.0f, 0.0f, pow(sigmaPos, 2), 0.0f, 0.0f, 0.f, pow(sigmaPos, 2));

        glm::mat3 R_alpha = glm::mat3(0.0f, 0.0f, 0.0f, 0.0f, pow(sigmaRot * abs(v.z), 2), 0.0f, 0.0f, 0.0f,
                                      pow(sigmaRot * abs(v.y), 2));

        glm::mat3 R_beta = glm::mat3(pow(sigmaRot * abs(v.z), 2), 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                     pow(sigmaRot * abs(v.x), 2));

        glm::mat3 R_gamma = glm::mat3(pow(sigmaRot * abs(v.y), 2), 0.0f, 0.0f, 0.0f, pow(sigmaRot * abs(v.x), 2), 0.0f,
                                      0.0f, 0.0f, 0.0f);

        sigma = sigma + R_alpha + R_beta + R_gamma;

        sigma = glm::mat3(glm::inverse(modelview)) * sigma * glm::mat3(modelview);

        sigma = sigma + posSigma;

        translation.x += noiseTransX;
        translation.y += noiseTransY;
        translation.z += noiseTransZ;
        auto trans = glm::translate(translation);

        Minv = glm::inverse(trans * rot);
      } else {
        sigma = glm::mat3(glm::inverse(modelview)) * sigma * glm::mat3(modelview);
      }

      auto eigs = eigenvalues(sigma); // ordered by magnitude
      cov1.x = sigma[0][0];
      cov1.y = sigma[1][1];
      cov1.z = sigma[2][2];
      cov2.x = sigma[0][1];
      cov2.y = sigma[0][2];
      cov2.z = sigma[1][2];
      cov1.w = minUncertainty;
      cov2.w = maxUncertainty;

      covariances1.at(j * HEIGHT + i) = cov1;
      covariances2.at(j * HEIGHT + i) = cov2;

      auto wp = Minv * glm::vec4(v, 1.0f);
      auto wn = glm::transpose(glm::inverse(Minv)) * glm::vec4(n, 0.0f);

      // float dz = gradIntensity.at(j*HEIGHT + i);
      // if(dz > 0.05){
      //   continue;
      // }

      glm::vec4 cameraPos = glm::inverse(modelview) * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);

      Point p;
      p.position = float4{wp.x, wp.y, wp.z, 1.0f};
      p.normal = float4{wn.x, wn.y, wn.z, 0.0f};
      p.confidence = 1;
      p.covariance1 = covariances1.at(j * HEIGHT + i);
      p.covariance2 = covariances2.at(j * HEIGHT + i);
      p.radius = radius;
      p.color = float4{uniform(generator), uniform(generator), uniform(generator), 1.0f};
      p.curvature = float2{curvature.x, curvature.y};
      p.e1 = float4{F2.e1.x, F2.e1.y, F2.e1.z, 0.0f};
      p.cameraPos = float4{cameraPos.x, cameraPos.y, cameraPos.z, 1.0f};
      p.gradIntensity = gradIntensity.at(j * HEIGHT + i);
      p.gradSlope = gradSlope.at(j*HEIGHT + i);

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        continue;
      }
      if (n.x == 0 && n.y == 0 && n.z == 0) {
        continue;
      }

      points.push_back(p);
    }
  }

  std::cout << "MinCurv: " << minCurv2 << std::endl;
  std::cout << "MaxCurv: " << maxCurv2 << std::endl;
  std::cout << "MinAngle: " << minAngle << std::endl;
  std::cout << "MaxAngle: " << maxAngle << std::endl;

  delete[] depthImg;
  return points;
}

std::vector<Point> Simulator::getPointsAndColorFromFile(const std::string &depthPath, const std::string &colorPath, const glm::mat4 &extrinsics,
                                                     const glm::mat3 &intrinsics, float scale, const glm::vec3 &flatcolor, float offset, float depth_cutoff) {
#pragma omp declare reduction (merge : std::vector<std::pair<Point, Point>> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction (merge2 : std::vector<Point> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction (merge3 : std::vector<glm::vec3> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))

  std::vector<uint8_t> rawDepth;
  unsigned int w, h;
  lodepng::decode(rawDepth, w, h, depthPath, LCT_GREY, 16U);

  int color_w, color_h, bpp;
  uint8_t* colorImg = stbi_load(colorPath.c_str(), &color_w, &color_h, &bpp, 3);

  const float fx = intrinsics[0][0];
  const float fy = intrinsics[1][1];
  const float cx = intrinsics[0][2];
  const float cy = intrinsics[1][2];

  std::vector<std::pair<uint8_t, uint8_t>> bytePairs(rawDepth.size() / 2);
#pragma omp parallel for
  for (int i = 0; i < rawDepth.size(); i += 2) {
    uint8_t msb = rawDepth.at(i);
    uint8_t lsb = rawDepth.at(i + 1);
    bytePairs.at(i / 2) = std::make_pair(msb, lsb);
  }

  float *depthImg = new float[h * w];

  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      uint16_t msb = static_cast<uint16_t>(bytePairs.at(i * w + j).first) << 8;
      uint16_t lsb = static_cast<uint16_t>(bytePairs.at(i * w + j).second);

      uint16_t pixel = msb + lsb;
      depthImg[i * w + j] = static_cast<float>(pixel) / scale - offset * 1e-3;
    }
  }

  std::vector<glm::vec3> vPos(w * h);
  std::vector<glm::vec3> vPosSmooth(w * h);
  std::vector<glm::vec3> vNormal(w * h);
  std::vector<glm::vec3> vNormalSmooth(w * h);
  std::vector<float4> covariances1(w * h);
  std::vector<float4> covariances2(w * h);
  std::vector<float4> colors(w * h);

  #pragma omp parallel for
  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      const float x = w - static_cast<float>(j) + 0.5f;
      const float y = h - static_cast<float>(i) + 0.5f;
      const float d = depthImg[i * w + j];

      if(d >  depth_cutoff) continue;

      glm::vec3 p;
      p.z = d;
      p.x = (x - cx) * d / fx;
      p.y = (y - cy) * d / fy;

      if (d > DEPTH_MIN && d < DEPTH_MAX) {

        if(colorImg[(i * w + j) * 3 + 0] == 0 && colorImg[(i * w + j) * 3 + 1] == 0 && colorImg[(i * w + j) * 3 + 2] == 0){
          vPos.at(i*w+j) = glm::vec3(0);
          continue;
        }

        vPos.at(i * w + j) = p;

        float r = colorImg[(i * w + j) * 3 + 0] / 255.0f;
        float g = colorImg[(i * w + j) * 3 + 1] / 255.0f;
        float b = colorImg[(i * w + j) * 3 + 2] / 255.0f;
        float a = 1.0f;

        colors.at(i * w + j) = float4{r, g, b, a};

      } else {
        vPos.at(i * w + j) = glm::vec3(0);
      }
    }
  }

  stbi_image_free(colorImg);

  std::vector<LocalCoordinateSystem> sigmaSystems(WIDTH * HEIGHT);

  #pragma omp parallel for
  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      auto v = vPos.at(i * w + j);
      float z = glm::length(v);

      float fx = intrinsics[0][0];
      float fy = intrinsics[1][1];

      float meanFocal = (fx + fy) / 2.0f;
      float radius = glm::root_two<float>() * (abs(v.z) / meanFocal);

      float sigma_L = 1.2f*radius; //* (0.8f + 0.035f * theta / (glm::half_pi<float>() - theta));
      float sigma_z = 3.5 - 0.5*z + 0.3*z*z + 0.1*glm::pow(z, 3.0/2.0);
      sigma_z /= 1000.0;

      LocalCoordinateSystem F;

      F.e3 = glm::normalize(v);
      F.e1 = glm::vec3(1.0f, 0.0f, 0.0f);
      F.e2 = glm::normalize(glm::cross(F.e3, F.e1));
      F.e1 = glm::normalize(F.e1 - glm::dot(F.e3, F.e1) * F.e3);
      F.e2 = F.e2 - glm::dot(F.e3, F.e2) * F.e3 - glm::dot(F.e1, F.e2) * F.e1;

      sigmaSystems.at(i * w + j) = F;

      glm::mat3 sigma = glm::mat3(sigma_L, 0, 0, 0, sigma_L, 0, 0, 0, sigma_z);
      glm::mat3 V = glm::transpose(glm::mat3(F.e1, F.e2, F.e3));

      sigma = sigma * sigma;

      sigma = glm::transpose(V) * sigma * V;
      sigma = glm::mat3(glm::inverse(extrinsics)) * sigma * glm::mat3(extrinsics);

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

      covariances1.at(i * w + j) = (covariance1);
      covariances2.at(i * w + j) = (covariance2);

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        vPos.at(i * w + j) = glm::vec3(0.0f);
        continue;
      } else {
        vPos.at(i * w + j) = v;
      }
    }
  }

  glm::vec3 *devTexture;
  glm::vec3 *devSmoothedTexture;

  cudaMalloc(&devTexture, sizeof(glm::vec3) * w * h);
  cudaMalloc(&devSmoothedTexture, sizeof(glm::vec3) * w * h);

  checkCudaErrors(cudaMemcpy(devTexture, vPos.data(), sizeof(glm::vec3) * w * h, cudaMemcpyHostToDevice));
  launchBilateralFilter(devTexture, devSmoothedTexture, w, h, 0.111111f, 0.016667f);
  checkCudaErrors(cudaMemcpy(vPosSmooth.data(), devSmoothedTexture, sizeof(glm::vec3) * w * h, cudaMemcpyDeviceToHost));

  // normal estimation
  #pragma omp parallel for
  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      vNormal.at(i*w + j) = glm::vec3(0.0f);

      if (i + 1 == h || j + 1 == w)
        continue;

      if (i == 0 || j == 0)
        continue;


      auto v11 = vPosSmooth.at(i * w + j);
      auto v21 = vPosSmooth.at((i + 1) * w + j);
      auto v12 = vPosSmooth.at(i * w + j + 1);
      auto v01 = vPosSmooth.at((i - 1) * w + j);
      auto v10 = vPosSmooth.at(i * w + (j - 1));

      bool valid11 = !glm::all(glm::equal(v11, glm::vec3(0)));
      bool valid12 = !glm::all(glm::equal(v12, glm::vec3(0)));
      bool valid21 = !glm::all(glm::equal(v21, glm::vec3(0)));
      bool valid10 = !glm::all(glm::equal(v21, glm::vec3(0)));
      bool valid01 = !glm::all(glm::equal(v21, glm::vec3(0)));

      if (valid11 && valid12 && valid21 && valid10 && valid01) {

        float maxDist =
            std::max({glm::length(v11 - v12), glm::length(v11 - v21), glm::length(v11 - v10), glm::length(v11 - v01)});
        // if(maxDist > 0.01f) continue;
        auto n = glm::normalize(glm::cross(v12 - v10, v21 - v01));
        if (glm::dot(v11, n) > 0.0f) {
          n = -n;
        }

        // if (glm::degrees(abs(glm::acos(glm::dot(-glm::normalize(v11), n)))) > 89.0f)
        //   continue;

        // if (glm::degrees(abs(glm::acos(glm::dot(-glm::normalize(v11), n)))) > 70.0f)
        //   continue;
        if (!glm::any(glm::isnan(n)) && !glm::any(glm::isnan(n))) {
          vNormal.at(i * w + j) = glm::normalize(n);
        }
      }
    }
  }

  glm::vec2 *devCurvatureTexture;
  glm::vec3 *devNormalTexture;
  glm::vec3 *devDirectionTexture;
  glm::vec3 *devNormalSmoothedTexture;

  cudaMalloc(&devCurvatureTexture, sizeof(glm::vec2) * w * h);
  cudaMalloc(&devNormalTexture, sizeof(glm::vec3) * w * h);
  cudaMalloc(&devDirectionTexture, sizeof(glm::vec3) * w * h);
  cudaMalloc(&devNormalSmoothedTexture, sizeof(glm::vec3) * w * h);
  
  // smooth normals
  checkCudaErrors(
      cudaMemcpy(devTexture, vPosSmooth.data(), sizeof(glm::vec3) * w * h, cudaMemcpyHostToDevice));
  checkCudaErrors(
      cudaMemcpy(devNormalTexture, vNormal.data(), sizeof(glm::vec3) * w * h, cudaMemcpyHostToDevice));
  launchBilateralNormalFilter(devSmoothedTexture, devNormalTexture, devNormalSmoothedTexture, w, h, 0.5f,
                              0.000002f);
  checkCudaErrors(
      cudaMemcpy(vNormalSmooth.data(), devNormalSmoothedTexture, sizeof(glm::vec3) * w * h, cudaMemcpyDeviceToHost));
  
  std::vector<glm::vec2> curvatures(w * h);
  std::vector<glm::vec3> directions(w * h);
  checkCudaErrors(
      cudaMemcpy(devTexture, vPosSmooth.data(), sizeof(glm::vec3) * h * w, cudaMemcpyHostToDevice));
  launchCurvatureKernel(devTexture, devNormalSmoothedTexture, devCurvatureTexture, devDirectionTexture, w, h,
                        20.0f, 20.0f);
  checkCudaErrors(
      cudaMemcpy(curvatures.data(), devCurvatureTexture, sizeof(glm::vec2) * w * h, cudaMemcpyDeviceToHost));
  checkCudaErrors(
      cudaMemcpy(directions.data(), devDirectionTexture, sizeof(glm::vec3) * w * h, cudaMemcpyDeviceToHost));
  
  std::vector<Point> points;

  float minCurv2 = 999999999999.0f;
  float maxCurv2 = 0.0f;
  float minAngle = 999999999999.0f;
  float maxAngle = 0.0f;

  // fill up points vector
  std::uniform_real_distribution<float> uniform(0, 1);
  std::default_random_engine generator;
  generator.seed(std::time(nullptr));
  for (int i = 0; i < h; i++) {
    if (i == 0 || i == h - 1)
      continue;
    for (int j = 0; j < w; j++) {
      if (j == 0 || j == w - 1)
        continue;
      auto v = vPos.at(i * w + j);

      auto length = glm::length(v);
      if (length <= NEAR || length >= FAR)
        continue;
      auto n = vNormal.at(i * w + j);
      if(n.x == 0 && n.y == 0 && n.z == 0){
        continue;
      }
      auto curvature = curvatures.at(i * w + j);

      float fx = intrinsics[0][0];
      float fy = intrinsics[1][1];

      float meanFocal = (fx + fy) / 2.0f;
      float radius = glm::root_two<float>() * (abs(v.z) / meanFocal);
      float radius_n = radius;
      radius_n = radius_n / abs(n.z);
      radius = std::min(2.0f * radius, radius_n);

      auto angle_to_viewdir = glm::degrees(glm::acos(glm::dot(glm::vec3(0.0f, 0.0f, 1.0f), n)));
      minAngle = std::min(angle_to_viewdir, minAngle);
      maxAngle = std::max(angle_to_viewdir, maxAngle);
      auto linear_scale_transfer_function = 0.0f + angle_to_viewdir / 75.0f;
      auto gamma = 0.02f;
      auto radius_scale = glm::clamp(glm::pow(linear_scale_transfer_function, gamma), 0.0f, 1.0f);
      radius *= radius_scale;
      if(radius == 0.0f) continue;

      // transform to world space
      auto Minv = glm::inverse(extrinsics);
      auto cov1 = covariances1.at(i * w + j);
      auto cov2 = covariances2.at(i * w + j);
      auto minUncertainty = cov1.w;
      auto maxUncertainty = cov2.w;
      glm::mat3 sigma = glm::mat3(cov1.x, cov2.x, cov2.y, cov2.x, cov1.y, cov2.z, cov2.y, cov2.z, cov1.z);
      sigma = glm::mat3(extrinsics) * sigma * glm::inverse(glm::mat3(extrinsics));
      auto F1 = sigmaSystems.at(i * w + j);
      LocalCoordinateSystem F2;
      auto principalDirection = directions.at(i * w + j);
      F2.e1 = glm::normalize(principalDirection);
      F2.e3 = glm::normalize(n);
      F2.e2 = glm::normalize(glm::cross(F2.e3, F2.e1));

      // both matrices are orthogonal
      glm::mat3 F1_to_V = glm::mat3(F1.e1, F1.e2, F1.e3);
      glm::mat3 F2_to_V = glm::mat3(F2.e3, F2.e2, F2.e1);
      auto V_to_F1 = glm::transpose(F1_to_V);
      auto V_to_F2 = glm::transpose(F2_to_V);
      glm::mat3 F1_to_F2 = V_to_F2 * F1_to_V; // matrix that rotates vectors in frame F1 to frame F2

      auto sigmaF1 = V_to_F1 * sigma * F1_to_V;

      const float maxCurv = 1000.0f;
      const float minCurv = 1.0f;
      float meanCurvature = 0.5 * (abs(curvature.x) + abs(curvature.y));
      float weight = glm::smoothstep(0.0f, maxCurv, meanCurvature);
      float one_minus_weight = 1.0f - weight;

      float kappa1 = abs(curvature.x);
      float kappa2 = abs(curvature.y);
      minCurv2 = std::min({kappa1, kappa2, minCurv2});
      maxCurv2 = std::max({kappa1, kappa2, maxCurv2});

      kappa1 = std::min(kappa1, 100.0f);
      kappa2 = std::min(kappa2, 100.0f);
      kappa1 = std::max(kappa1, 1.0f);
      kappa2 = std::max(kappa2, 1.0f);

      // clang-format off
      glm::mat3 scale = glm::mat3(
        10000.0f, 0.0f, 0.0f,
        0.0f, kappa2, 0.0f,
        0.0f, 0.0f, kappa1
      );
      scale = glm::inverse(scale);
      scale /= 1000.0f;
      // clang-format on
      scale = F2_to_V * scale * V_to_F2;
      float f = glm::clamp(glm::exp(glm::clamp(meanCurvature, 0.0f, 1000.0f)), 0.0f, 20.0f);
      
      // clang-format off
      glm::mat3 scale2 = glm::mat3(
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, f
      );
      // clang-format on
      scale2 = F1_to_V * scale2 * V_to_F1;

      sigma = glm::mat3(glm::inverse(extrinsics)) * sigma * glm::mat3(extrinsics);
      auto eigs = eigenvalues(sigma); // ordered by magnitude
      cov1.x = sigma[0][0];
      cov1.y = sigma[1][1];
      cov1.z = sigma[2][2];
      cov2.x = sigma[0][1];
      cov2.y = sigma[0][2];
      cov2.z = sigma[1][2];
      cov1.w = minUncertainty;
      cov2.w = maxUncertainty;
      covariances1.at(i * w + j) = cov1;
      covariances2.at(i * w + j) = cov2;

      auto wp = Minv * glm::vec4(v, 1.0f);
      auto wn = glm::transpose(glm::inverse(Minv)) * glm::vec4(n, 0.0f);

      glm::vec4 cameraPos = glm::vec4(glm::normalize(v), 1.0f);

      Point p;
      p.position = float4{wp.x, wp.y, wp.z, 1.0f};
      p.normal = float4{wn.x, wn.y, wn.z, 0.0f};
      p.confidence = 1;
      p.covariance1 = covariances1.at(i * w + j);
      p.covariance2 = covariances2.at(i * w + j);
      p.radius = radius;
      p.color = colors.at(i * w + j);
      p.curvature = float2{curvature.x, curvature.y};
      p.cameraPos = float4{cameraPos.x, cameraPos.y, cameraPos.z, 1.0f};
      p.e1 = float4{F2.e1.x, F2.e1.y, F2.e1.z, 0.0f};
      p.gradIntensity = 0.0f;
      p.gradSlope = 0.0f;

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        continue;
      }
      if (n.x == 0 && n.y == 0 && n.z == 0) {
        continue;
      }

      points.push_back(p);
    }
  }

  std::cout << "MinCurv: " << minCurv2 << std::endl;
  std::cout << "MaxCurv: " << maxCurv2 << std::endl;
  std::cout << "MinAngle: " << minAngle << std::endl;
  std::cout << "MaxAngle: " << maxAngle << std::endl;

  delete[] depthImg;
  return points;
}

std::vector<Point> Simulator::getPointsFromDepthFile(const std::string &filePath, const glm::mat4 &extrinsics,
                                                     const glm::mat3 &intrinsics, float scale, const glm::vec3 &flatcolor, float offset) {
#pragma omp declare reduction (merge : std::vector<std::pair<Point, Point>> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction (merge2 : std::vector<Point> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction (merge3 : std::vector<glm::vec3> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))

  std::vector<uint8_t> rawDepth;
  unsigned int w, h;
  lodepng::decode(rawDepth, w, h, filePath, LCT_GREY, 16U);

  const float fx = intrinsics[0][0];
  const float fy = intrinsics[1][1];
  const float cx = intrinsics[0][2];
  const float cy = intrinsics[1][2];

  std::vector<std::pair<uint8_t, uint8_t>> bytePairs(rawDepth.size() / 2);
#pragma omp parallel for
  for (int i = 0; i < rawDepth.size(); i += 2) {
    uint8_t msb = rawDepth.at(i);
    uint8_t lsb = rawDepth.at(i + 1);
    bytePairs.at(i / 2) = std::make_pair(msb, lsb);
  }

  float *depthImg = new float[h * w];

  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      uint16_t msb = static_cast<uint16_t>(bytePairs.at(i * w + j).first) << 8;
      uint16_t lsb = static_cast<uint16_t>(bytePairs.at(i * w + j).second);

      uint16_t pixel = msb + lsb;
      depthImg[i * w + j] = static_cast<float>(pixel) / scale - offset * 1e-3;
    }
  }

  std::vector<glm::vec3> vPos(w * h);
  std::vector<glm::vec3> vPosSmooth(w * h);
  std::vector<glm::vec3> vNormal(w * h);
  std::vector<glm::vec3> vNormalSmooth(w * h);
  std::vector<float4> covariances1(w * h);
  std::vector<float4> covariances2(w * h);

  #pragma omp parallel for
  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      const float x = w - static_cast<float>(j) + 0.5f;
      const float y = h - static_cast<float>(i) + 0.5f;
      const float d = depthImg[i * w + j];

      glm::vec3 p;
      p.z = d;
      p.x = (x - cx) * d / fx;
      p.y = (y - cy) * d / fy;

      if (d > DEPTH_MIN && d < DEPTH_MAX) {
        vPos.at(i * w + j) = p;
      } else {
        vPos.at(i * w + j) = glm::vec3(0);
      }
    }
  }

  std::vector<LocalCoordinateSystem> sigmaSystems(WIDTH * HEIGHT);

  #pragma omp parallel for
  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      auto v = vPos.at(i * w + j);
      float z = glm::length(v);

      float fx = intrinsics[0][0];
      float fy = intrinsics[1][1];

      float meanFocal = (fx + fy) / 2.0f;
      float radius = glm::root_two<float>() * (abs(v.z) / meanFocal);

      float sigma_L = radius; //* (0.8f + 0.035f * theta / (glm::half_pi<float>() - theta));
      float sigma_z = 3.5 - 0.5*z + 0.3*z*z + 0.1*glm::pow(z, 3.0/2.0);
      sigma_z /= 1000.0;

      LocalCoordinateSystem F;

      F.e3 = glm::normalize(v);
      F.e1 = glm::vec3(1.0f, 0.0f, 0.0f);
      F.e2 = glm::normalize(glm::cross(F.e3, F.e1));
      F.e1 = glm::normalize(F.e1 - glm::dot(F.e3, F.e1) * F.e3);
      F.e2 = F.e2 - glm::dot(F.e3, F.e2) * F.e3 - glm::dot(F.e1, F.e2) * F.e1;

      sigmaSystems.at(i * w + j) = F;

      glm::mat3 sigma = glm::mat3(sigma_L, 0, 0, 0, sigma_L, 0, 0, 0, sigma_z);
      glm::mat3 V = glm::transpose(glm::mat3(F.e1, F.e2, F.e3));

      sigma = sigma * sigma;

      sigma = glm::transpose(V) * sigma * V;
      sigma = glm::mat3(glm::inverse(extrinsics)) * sigma * glm::mat3(extrinsics);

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

      covariances1.at(i * w + j) = (covariance1);
      covariances2.at(i * w + j) = (covariance2);

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        vPos.at(i * w + j) = glm::vec3(0.0f);
        continue;
      } else {
        vPos.at(i * w + j) = v;
      }
    }
  }

  glm::vec3 *devTexture;
  glm::vec3 *devSmoothedTexture;

  cudaMalloc(&devTexture, sizeof(glm::vec3) * w * h);
  cudaMalloc(&devSmoothedTexture, sizeof(glm::vec3) * w * h);

  checkCudaErrors(cudaMemcpy(devTexture, vPos.data(), sizeof(glm::vec3) * w * h, cudaMemcpyHostToDevice));
  launchBilateralFilter(devTexture, devSmoothedTexture, w, h, 20.2f, 0.02f);
  checkCudaErrors(cudaMemcpy(vPosSmooth.data(), devSmoothedTexture, sizeof(glm::vec3) * w * h, cudaMemcpyDeviceToHost));

  // normal estimation
  #pragma omp parallel for
  for (int i = 0; i < h; i++) {
    for (int j = 0; j < w; j++) {
      vNormal.at(i*w + j) = glm::vec3(0.0f);

      if (i + 1 == h || j + 1 == w)
        continue;

      if (i == 0 || j == 0)
        continue;


      auto v11 = vPosSmooth.at(i * w + j);
      auto v21 = vPosSmooth.at((i + 1) * w + j);
      auto v12 = vPosSmooth.at(i * w + j + 1);
      auto v01 = vPosSmooth.at((i - 1) * w + j);
      auto v10 = vPosSmooth.at(i * w + (j - 1));

      bool valid11 = !glm::all(glm::equal(v11, glm::vec3(0)));
      bool valid12 = !glm::all(glm::equal(v12, glm::vec3(0)));
      bool valid21 = !glm::all(glm::equal(v21, glm::vec3(0)));
      bool valid10 = !glm::all(glm::equal(v21, glm::vec3(0)));
      bool valid01 = !glm::all(glm::equal(v21, glm::vec3(0)));

      if (valid11 && valid12 && valid21 && valid10 && valid01) {

        float maxDist =
            std::max({glm::length(v11 - v12), glm::length(v11 - v21), glm::length(v11 - v10), glm::length(v11 - v01)});
        // if(maxDist > 0.01f) continue;
        auto n = glm::normalize(glm::cross(v12 - v10, v21 - v01));
        if (glm::dot(v11, n) > 0.0f) {
          n = -n;
        }

        if (glm::degrees(abs(glm::acos(glm::dot(-glm::normalize(v11), n)))) > 75.0f)
          continue;

        // if (glm::degrees(abs(glm::acos(glm::dot(-glm::normalize(v11), n)))) > 70.0f)
        //   continue;
        if (!glm::any(glm::isnan(n)) && !glm::any(glm::isnan(n))) {
          vNormal.at(i * w + j) = glm::normalize(n);
        }
      }
    }
  }

  glm::vec2 *devCurvatureTexture;
  glm::vec3 *devNormalTexture;
  glm::vec3 *devDirectionTexture;
  glm::vec3 *devNormalSmoothedTexture;

  cudaMalloc(&devCurvatureTexture, sizeof(glm::vec2) * w * h);
  cudaMalloc(&devNormalTexture, sizeof(glm::vec3) * w * h);
  cudaMalloc(&devDirectionTexture, sizeof(glm::vec3) * w * h);
  cudaMalloc(&devNormalSmoothedTexture, sizeof(glm::vec3) * w * h);
  
  // smooth normals
  checkCudaErrors(
      cudaMemcpy(devTexture, vPosSmooth.data(), sizeof(glm::vec3) * w * h, cudaMemcpyHostToDevice));
  checkCudaErrors(
      cudaMemcpy(devNormalTexture, vNormal.data(), sizeof(glm::vec3) * w * h, cudaMemcpyHostToDevice));
  launchBilateralNormalFilter(devSmoothedTexture, devNormalTexture, devNormalSmoothedTexture, w, h, 0.5f,
                              0.000002f);
  checkCudaErrors(
      cudaMemcpy(vNormalSmooth.data(), devNormalSmoothedTexture, sizeof(glm::vec3) * w * h, cudaMemcpyDeviceToHost));
  
  std::vector<glm::vec2> curvatures(w * h);
  std::vector<glm::vec3> directions(w * h);
  checkCudaErrors(
      cudaMemcpy(devTexture, vPosSmooth.data(), sizeof(glm::vec3) * h * w, cudaMemcpyHostToDevice));
  launchCurvatureKernel(devTexture, devNormalSmoothedTexture, devCurvatureTexture, devDirectionTexture, w, h,
                        20.0f, 20.0f);
  checkCudaErrors(
      cudaMemcpy(curvatures.data(), devCurvatureTexture, sizeof(glm::vec2) * w * h, cudaMemcpyDeviceToHost));
  checkCudaErrors(
      cudaMemcpy(directions.data(), devDirectionTexture, sizeof(glm::vec3) * w * h, cudaMemcpyDeviceToHost));
  
  std::vector<Point> points;

  float minCurv2 = 999999999999.0f;
  float maxCurv2 = 0.0f;
  float minAngle = 999999999999.0f;
  float maxAngle = 0.0f;

  // fill up points vector
  std::uniform_real_distribution<float> uniform(0, 1);
  std::default_random_engine generator;
  generator.seed(std::time(nullptr));
  for (int i = 0; i < h; i++) {
    if (i == 0 || i == h - 1)
      continue;
    for (int j = 0; j < w; j++) {
      if (j == 0 || j == w - 1)
        continue;
      auto v = vPos.at(i * w + j);

      auto length = glm::length(v);
      if (length <= NEAR || length >= FAR)
        continue;
      auto n = vNormalSmooth.at(i * w + j);
      if(n.x == 0 && n.y == 0 && n.z == 0){
        continue;
      }
      auto curvature = curvatures.at(i * w + j);

      float fx = intrinsics[0][0];
      float fy = intrinsics[1][1];

      float meanFocal = (fx + fy) / 2.0f;
      float radius = glm::root_two<float>() * (abs(v.z) / meanFocal);
      float radius_n = radius;
      radius_n = radius_n / abs(n.z);
      radius = std::min(2.0f * radius, radius_n);

      auto angle_to_viewdir = glm::degrees(glm::acos(glm::dot(glm::vec3(0.0f, 0.0f, 1.0f), n)));
      minAngle = std::min(angle_to_viewdir, minAngle);
      maxAngle = std::max(angle_to_viewdir, maxAngle);
      auto linear_scale_transfer_function = 0.0f + angle_to_viewdir / 75.0f;
      auto gamma = 0.02f;
      auto radius_scale = glm::clamp(glm::pow(linear_scale_transfer_function, gamma), 0.0f, 1.0f);
      radius *= radius_scale;
      if(radius == 0.0f) continue;

      // transform to world space
      auto Minv = glm::inverse(extrinsics);
      auto cov1 = covariances1.at(i * w + j);
      auto cov2 = covariances2.at(i * w + j);
      glm::mat3 sigma = glm::mat3(cov1.x, cov2.x, cov2.y, cov2.x, cov1.y, cov2.z, cov2.y, cov2.z, cov1.z);
      sigma = glm::mat3(extrinsics) * sigma * glm::inverse(glm::mat3(extrinsics));
      auto F1 = sigmaSystems.at(i * w + j);
      LocalCoordinateSystem F2;
      auto principalDirection = directions.at(i * w + j);
      F2.e1 = glm::normalize(principalDirection);
      F2.e3 = glm::normalize(n);
      F2.e2 = glm::normalize(glm::cross(F2.e3, F2.e1));

      // both matrices are orthogonal
      glm::mat3 F1_to_V = glm::mat3(F1.e1, F1.e2, F1.e3);
      glm::mat3 F2_to_V = glm::mat3(F2.e3, F2.e2, F2.e1);
      auto V_to_F1 = glm::transpose(F1_to_V);
      auto V_to_F2 = glm::transpose(F2_to_V);
      glm::mat3 F1_to_F2 = V_to_F2 * F1_to_V; // matrix that rotates vectors in frame F1 to frame F2

      auto sigmaF1 = V_to_F1 * sigma * F1_to_V;

      const float maxCurv = 1000.0f;
      const float minCurv = 1.0f;
      float meanCurvature = 0.5 * (abs(curvature.x) + abs(curvature.y));
      float weight = glm::smoothstep(0.0f, maxCurv, meanCurvature);
      float one_minus_weight = 1.0f - weight;

      float kappa1 = abs(curvature.x);
      float kappa2 = abs(curvature.y);
      minCurv2 = std::min({kappa1, kappa2, minCurv2});
      maxCurv2 = std::max({kappa1, kappa2, maxCurv2});

      kappa1 = std::min(kappa1, 100.0f);
      kappa2 = std::min(kappa2, 100.0f);
      kappa1 = std::max(kappa1, 1.0f);
      kappa2 = std::max(kappa2, 1.0f);

      // clang-format off
      glm::mat3 scale = glm::mat3(
        10000.0f, 0.0f, 0.0f,
        0.0f, kappa2, 0.0f,
        0.0f, 0.0f, kappa1
      );
      scale = glm::inverse(scale);
      scale /= 1000.0f;
      // clang-format on
      scale = F2_to_V * scale * V_to_F2;
      float f = glm::clamp(glm::exp(glm::clamp(meanCurvature, 0.0f, 1000.0f)), 0.0f, 20.0f);
      
      // clang-format off
      glm::mat3 scale2 = glm::mat3(
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, f
      );
      // clang-format on
      scale2 = F1_to_V * scale2 * V_to_F1;

      sigma = glm::mat3(glm::inverse(extrinsics)) * sigma * glm::mat3(extrinsics);
      auto eigs = eigenvalues(sigma); // ordered by magnitude
      // sigma = glm::mat3(1);
      cov1.x = sigma[0][0];
      cov1.y = sigma[1][1];
      cov1.z = sigma[2][2];
      cov2.x = sigma[0][1];
      cov2.y = sigma[0][2];
      cov2.z = sigma[1][2];
      covariances1.at(i * w + j) = cov1;
      covariances2.at(i * w + j) = cov2;

      auto wp = Minv * glm::vec4(v, 1.0f);
      auto wn = glm::transpose(glm::inverse(Minv)) * glm::vec4(n, 0.0f);

      glm::vec4 cameraPos = extrinsics * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);

      Point p;
      p.position = float4{wp.x, wp.y, wp.z, 1.0f};
      p.normal = float4{wn.x, wn.y, wn.z, 0.0f};
      p.confidence = 1;
      p.covariance1 = covariances1.at(i * w + j);
      p.covariance2 = covariances2.at(i * w + j);
      p.radius = radius;
      p.color = float4{flatcolor.x, flatcolor.y, flatcolor.z, 1.0f};
      p.curvature = float2{curvature.x, curvature.y};
      p.e1 = float4{F2.e1.x, F2.e1.y, F2.e1.z, 0.0f};
      p.cameraPos = float4{cameraPos.x, cameraPos.y, cameraPos.z, 1.0f};
      p.gradIntensity = 0.0f;
      p.gradSlope = 0.0f;

      if (v.x == 0 && v.y == 0 && v.z == 0) {
        continue;
      }
      if (n.x == 0 && n.y == 0 && n.z == 0) {
        continue;
      }

      points.push_back(p);
    }
  }

  std::cout << "MinCurv: " << minCurv2 << std::endl;
  std::cout << "MaxCurv: " << maxCurv2 << std::endl;
  std::cout << "MinAngle: " << minAngle << std::endl;
  std::cout << "MaxAngle: " << maxAngle << std::endl;

  delete[] depthImg;
  return points;
}

std::vector<Point> Simulator::fuseClouds(const std::vector<Point> &pcl1, const std::vector<Point> &pcl2) {
#pragma omp declare reduction (merge : std::vector<std::pair<Point, Point>> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))
#pragma omp declare reduction (merge2 : std::vector<Point> : omp_out.insert(omp_out.end(), omp_in.begin(), omp_in.end()))

  std::vector<std::pair<Point, Point>> correspondences;
  std::vector<Point> copy;

// find correspondences
#pragma omp parallel for reduction(merge : correspondences) reduction(merge2 : copy)
  for (int i = 0; i < pcl1.size(); i++) {
    const auto p1 = pcl1.at(i);
    float minDist = std::numeric_limits<float>::infinity();
    Point minDistPoint;
    for (const auto &p2 : pcl2) {

      auto pos1F4 = p1.position;
      auto pos2F4 = p2.position;
      auto pos1 = glm::vec3(pos1F4.x, pos1F4.y, pos1F4.z);
      auto pos2 = glm::vec3(pos2F4.x, pos2F4.y, pos2F4.z);

      auto cov11 = p1.covariance1;
      auto cov21 = p1.covariance2;
      auto cov12 = p2.covariance1;
      auto cov22 = p2.covariance2;
      auto sigma1 = glm::mat3(cov11.x, cov21.x, cov21.y, cov21.x, cov11.y, cov21.z, cov21.y, cov21.z, cov11.z);
      auto sigma2 = glm::mat3(cov12.x, cov22.x, cov22.y, cov22.x, cov12.y, cov22.z, cov22.y, cov22.z, cov12.z);

      auto A = glm::inverse(sigma1 + sigma2);

      float dist = glm::length(pos1 - pos2);

      if (dist < minDist) {
        minDistPoint = p2;
        minDist = dist;
      }
    }

    if (minDist < g_mlsScaleParam) {
      correspondences.push_back(std::make_pair(p1, minDistPoint));
    } else {
      copy.push_back(p1);
    }
  }

  // fuse
  for (const auto &pair : correspondences) {
    auto p1 = pair.first;
    auto p2 = pair.second;

    auto pos1F4 = p1.position;
    auto pos2F4 = p2.position;
    auto pos1 = glm::vec3(pos1F4.x, pos1F4.y, pos1F4.z);
    auto pos2 = glm::vec3(pos2F4.x, pos2F4.y, pos2F4.z);

    auto cov11 = p1.covariance1;
    auto cov21 = p1.covariance2;
    auto cov12 = p2.covariance1;
    auto cov22 = p2.covariance2;
    auto sigma1 = glm::mat3(cov11.x, cov21.x, cov21.y, cov21.x, cov11.y, cov21.z, cov21.y, cov21.z, cov11.z);
    auto sigma2 = glm::mat3(cov12.x, cov22.x, cov22.y, cov22.x, cov12.y, cov22.z, cov22.y, cov22.z, cov12.z);

    auto A = glm::inverse(glm::inverse(sigma1) + glm::inverse(sigma2));

    auto mu = A * (glm::inverse(sigma1) * pos1 + glm::inverse(sigma2) * pos2);

    auto n1 = glm::vec3(p1.normal.x, p1.normal.y, p1.normal.z);
    auto n2 = glm::vec3(p2.normal.x, p2.normal.y, p2.normal.z);
    auto n = glm::normalize((p1.confidence * n1 + p2.confidence * n2) / (p1.confidence + p2.confidence));

    float4 position{mu.x, mu.y, mu.z, 1.0f};
    float4 covariance1;
    float4 covariance2;
    covariance1.x = A[0][0];
    covariance1.y = A[1][1];
    covariance1.z = A[2][2];
    covariance2.x = A[0][1];
    covariance2.y = A[0][2];
    covariance2.z = A[1][2];

    Point fused;
    fused.position = position;
    fused.normal = float4{n.x, n.y, n.z, 0.0f};
    fused.covariance1 = covariance1;
    fused.covariance2 = covariance2;
    fused.radius = std::min(p1.radius, p2.radius);
    fused.color = float4{1.0f, 0.0f, 0.0f, 1.0f};
    fused.confidence = p1.confidence + p2.confidence;

    copy.push_back(fused);
  }

  return copy;
}

std::pair<std::vector<glm::vec2>, std::vector<glm::vec3>>
Simulator::computeCurvatureCPU(const std::vector<glm::vec3> &positions, const std::vector<glm::vec3> &normals,
                               int width, int height, int radius, float threshold) {
  std::vector<glm::vec2> curvatures(width * height);
  std::vector<glm::vec3> directions(width * height);

#pragma omp parallel for
  for (int i = 0; i < height; i++) {
    for (int j = 0; j < width; j++) {
      auto p = positions.at(j * height + i);
      auto normal = normals.at(j * height + i);

      if (glm::length2(normal) == 0 || glm::any(glm::isnan(normal))) {
        continue;
      }

      int imin = glm::max(i - radius, 0);
      int imax = glm::min(i + radius, height - 1);
      int jmin = glm::max(j - radius, 0);
      int jmax = glm::min(j + radius, width - 1);

      float phi = glm::atan(normal.y, normal.x);
      glm::vec3 vect1 = glm::vec3(-glm::sin(phi), glm::cos(phi), 0);
      glm::vec3 vect2 = glm::normalize(glm::cross(normal, vect1));

      // clang-format off
      glm::mat4 transformNewToOri = glm::mat4(
        vect1.x, vect1.y, vect1.z, 0.0f,
        vect2.x, vect2.y, vect2.z, 0.0f,
        normal.x, normal.y, normal.z, 0.0f,
        p.x, p.y, p.z, 1.0f
      );
      // clang-format on

      glm::mat4 transformOriToNew = glm::inverse(transformNewToOri);

      glm::vec3 diagAtA = glm::vec3(0);
      glm::vec3 triangleAtA = glm::vec3(0);
      glm::vec3 vecAtB = glm::vec3(0);

      int valid = 0;
      for (int ii = imin; ii <= imax; ii++) {
        for (int jj = jmin; jj <= jmax; jj++) {
          if (ii == i && jj == j)
            continue;

          glm::vec3 nqi = normals.at(jj * height + ii);
          if (glm::length2(nqi) == 0 || glm::any(glm::isnan(nqi))) {
            continue;
          }

          glm::vec3 qi = positions.at(jj * height + ii);
          glm::vec3 pqi = qi - p;
          float norm_pqi = glm::length(pqi);
          if (norm_pqi <= 0 || norm_pqi >= threshold)
            continue;

          float inv_norm_pqi = 1.0f / norm_pqi;
          float alpha = glm::acos(glm::clamp(glm::dot(-normal, pqi * inv_norm_pqi), -1.0f, 1.0f));
          float beta = glm::acos(glm::clamp(glm::dot(normal, nqi), -1.0f, 1.0f));

          float sinAlpha = glm::sin(alpha);
          if (sinAlpha == 0)
            continue;

          float ki = -glm::sin(beta) * inv_norm_pqi / glm::sin(alpha);

          glm::vec2 qi_trans = glm::vec2(transformOriToNew * glm::vec4(qi, 1.0f));
          glm::vec2 n_xy = glm::vec2(transformOriToNew * glm::vec4(nqi, 0.0f));

          if (glm::dot(n_xy, qi_trans) < 0) {
            ki = -ki;
          }

          glm::vec3 Qi = glm::vec3(qi_trans.x, qi_trans.y, 0.0f);
          glm::vec3 pQi = glm::normalize(Qi);

          float theta = glm::acos(pQi.x);

          float cosTheta = glm::cos(theta);
          float sinTheta = glm::sin(theta);
          float sin2Theta = 2.0f * cosTheta * sinTheta;
          float cosTheta2 = cosTheta * cosTheta;
          float sinTheta2 = 1.0f - cosTheta2; // sinTheta*sinTheta;

          diagAtA.x += cosTheta2 * cosTheta2;
          diagAtA.y += sin2Theta * sin2Theta;
          diagAtA.z += sinTheta2 * sinTheta2;

          triangleAtA.x += sin2Theta * cosTheta2;
          triangleAtA.y += cosTheta2 * sinTheta2;
          triangleAtA.z += sin2Theta * sinTheta2;

          vecAtB.x += ki * cosTheta2;
          vecAtB.y += ki * sin2Theta;
          vecAtB.z += ki * sinTheta2;

          valid++;
        }
      } // end inner loop

      if (valid > 5) {
        // clang-format off
        glm::mat3 AtA = glm::mat3(
          diagAtA.x, triangleAtA.x, triangleAtA.y,
          triangleAtA.x, diagAtA.y, triangleAtA.z,
          triangleAtA.y, triangleAtA.z, diagAtA.z
        );
        // clang-format on

        glm::vec3 ABC = glm::inverse(AtA) * vecAtB;

        if (glm::any(glm::isnan(ABC)))
          continue;

        glm::vec2 eigenValues;
        glm::vec2 eigenVec1;

        if (ABC.y != 0) {
          float diff_ac = ABC.x - ABC.z;
          float add_ac = ABC.x + ABC.z;
          float _2b = 2.0f * ABC.y;
          float disc = sqrt(diff_ac * diff_ac + _2b * _2b);

          disc = add_ac >= 0.0f ? disc : -disc;

          eigenValues.x = 0.5f * (add_ac - disc);
          eigenValues.y = 0.5f * (add_ac + disc);

          if (fabsf(eigenValues.x) >= fabsf(eigenValues.y)) {
            eigenVec1.x = (diff_ac - disc) / _2b;
            eigenVec1.y = 1.0f;
          } else {
            float tempVal = eigenValues.x;
            eigenValues.x = eigenValues.y;
            eigenValues.y = tempVal;

            eigenVec1.x = (diff_ac + disc) / _2b;
            eigenVec1.y = 1.0f;
          }

          eigenVec1 = normalize(eigenVec1);
        } else {
          if (fabsf(ABC.x) >= fabsf(ABC.z)) {
            eigenValues.x = ABC.x;
            eigenValues.y = ABC.z;

            eigenVec1.x = 1.0f;
            eigenVec1.y = 0.0f;
          } else {
            eigenValues.x = ABC.z;
            eigenValues.y = ABC.x;

            eigenVec1.x = 0.0f;
            eigenVec1.y = 1.0f;
          }
        }

        glm::vec3 eigenV1Darboux = glm::vec3(eigenVec1.x, eigenVec1.y, 0.0f);
        eigenV1Darboux = transformNewToOri * glm::vec4(eigenV1Darboux, 0.0f);
        if (eigenV1Darboux.z < 0) {
          eigenV1Darboux = -eigenV1Darboux;
        }

        curvatures.at(j * height + i) = eigenValues;
        directions.at(j * height + i) = eigenV1Darboux;
      }
    }
  }
  return {curvatures, directions};
}

} // namespace splatting
