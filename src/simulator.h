#pragma once
#include <memory>
#include <vector>

#include <glad/glad.h>
#include <glm/glm.hpp>

#include "pointcloud.h"
#include "renderable.h"
#include "utils.h"

namespace splatting {

struct SimulatorNoiseInfo {
  bool cameraUncertainty;
  float positionNoiseSigma;
  float rotationNoiseSigma;
};

const SimulatorNoiseInfo DEFAULT_NOISE_INFO{false, 0.0f, 0.0f};

class Simulator {
private:
  GLuint m_depthTexture;
  GLuint m_fbo;

  glm::vec3 *m_devTexture;
  glm::vec3 *m_devSmoothedTexture;
  glm::vec3 *m_devNormalSmoothedTexture;
  glm::vec3 *m_devNormalTexture;
  glm::vec2 *m_devCurvatureTexture;
  glm::vec3 *m_devDirectionTexture;
  float *m_devEdgeTexture;
  float *m_devGradMagTexture;
  float *m_devGradSlopeTexture;

  void launchBilateralFilter(glm::vec3 *devTexture, glm::vec3 *smoothedTexture, int w, int h, float sigmaSpace = 0.2f,
                             float sigmaColor = 0.5f);
  void launchBilateralNormalFilter(glm::vec3 *devPosTexture, glm::vec3 *devNormalTexture, glm::vec3 *smoothedTexture, int w, int h, float sigmaSpace = 0.2f,
                             float sigmaColor = 0.5f);

  void launchCurvatureKernel(glm::vec3 *devPosTexture, glm::vec3 *devNormalTexture, glm::vec2 *outCurvTexture,
                             glm::vec3 *outDirTexture, int w, int h, float radius, float distThresh);

  void launchEdgeDetectionKernel(glm::vec3* devTexture, float* devGradMagTexture, float* devGradSlopeTexture, int w, int h, float smoothing_sigma=1.0f);
  void computeGaussian(float sigma = 1.0f);
  void initializeSobelFilter();

  std::pair<std::vector<glm::vec2>, std::vector<glm::vec3>> computeCurvatureCPU(const std::vector<glm::vec3> &positions,
                                                                                const std::vector<glm::vec3> &normals,
                                                                                int width, int height, int radius,
                                                                                float threshold);

public:
  Simulator();
  ~Simulator();
  std::vector<Point> getPointsFromDirection(const std::unique_ptr<IRenderable> &obj, const glm::mat4 &modelview, const float noiseMultiplicator = 1.0f,
                                            const SimulatorNoiseInfo &noiseInfo = DEFAULT_NOISE_INFO);
  std::vector<Point> getPointsFromDepthFile(const std::string &filePath, const glm::mat4 &extrinsics,
                                            const glm::mat3 &intrinsics, float scale = 5000.0f, const glm::vec3 &flatcolor = glm::vec3(1.0, 0.0, 0.0),
                                            float offset = 0.0f);

  std::vector<Point> getPointsAndColorFromFile(const std::string &depthPath, const std::string &colorPath, const glm::mat4 &extrinsics,
                                            const glm::mat3 &intrinsics, float scale = 5000.0f, const glm::vec3 &flatcolor = glm::vec3(1.0, 0.0, 0.0),
                                            float offset = 0.0f, float depth_cutoff = 8.0f);
  static std::vector<Point> fuseClouds(const std::vector<Point> &pcl1, const std::vector<Point> &pcl2);
};
} // namespace splatting
