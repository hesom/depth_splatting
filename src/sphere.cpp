#include "sphere.h"

#include "globalstate.h"

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <vector>

#include "lodepng.h"

namespace splatting {
Sphere::Sphere(unsigned int slices, unsigned int stacks) {
  // Generate sphere points
  using namespace glm;
  std::vector<vec3> positions;
  std::vector<vec3> normals;
  std::vector<unsigned int> indices;

  assert(slices >= 4);
  assert(stacks >= 2);

  for (int i = 0; i <= stacks; i++) {
    float ty = static_cast<float>(i) / stacks;
    float lat = ty * pi<float>();
    for (int j = 0; j <= slices; j++) {
      float tx = static_cast<float>(j) / slices;
      float lon = tx * 2.0f * pi<float>() - half_pi<float>();
      float sinlat = sin(lat);
      float coslat = cos(lat);
      float sinlon = sin(lon);
      float coslon = cos(lon);

      vec3 pos = vec3(sinlat * coslon, coslat, sinlat * sinlon);
      vec3 n = vec3(pos.x, pos.y, pos.z);
      positions.push_back(pos);
      normals.push_back(n);
      if (i < stacks && j < slices) {
        indices.push_back((i + 0) * (slices + 1) + (j + 0));
        indices.push_back((i + 0) * (slices + 1) + (j + 1));
        indices.push_back((i + 1) * (slices + 1) + (j + 0));
        indices.push_back((i + 0) * (slices + 1) + (j + 1));
        indices.push_back((i + 1) * (slices + 1) + (j + 1));
        indices.push_back((i + 1) * (slices + 1) + (j + 0));
      }
    }
  }

  m_mesh = std::make_unique<Mesh>(positions, normals, indices);

  glGenTextures(1, &m_saveDepthTexture);
  glBindTexture(GL_TEXTURE_2D, m_saveDepthTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, WIDTH, HEIGHT);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_saveColorTexture);
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, WIDTH, HEIGHT);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenFramebuffers(1, &m_saveFbo);
  glBindFramebuffer(GL_FRAMEBUFFER, m_saveFbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_saveDepthTexture, 0);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_saveColorTexture, 0);
  auto complete = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  if (complete != GL_FRAMEBUFFER_COMPLETE) {
    throw std::runtime_error("Framebuffer not complete!");
  }

  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glBindTexture(GL_TEXTURE_2D, 0);
}

Sphere::~Sphere() {
  glDeleteFramebuffers(1, &m_saveFbo);
  glDeleteTextures(1, &m_saveDepthTexture);
  glDeleteTextures(1, &m_saveColorTexture);
}

std::unique_ptr<Point> getPointsFromDirection(const glm::mat4 &modelview) { return std::make_unique<Point>(); }

void Sphere::render(const glm::mat4 &modelview, const glm::mat4 &projection) {
  m_mesh->render(modelview, projection);
  m_lastModelview = modelview;
  m_lastProjection = projection;
}

void Sphere::saveDepthToImage(const std::string &filename) {
  glBindFramebuffer(GL_FRAMEBUFFER, m_saveFbo);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  this->render(m_lastModelview, m_lastProjection);

  float *buffer = new float[WIDTH * HEIGHT];
  float *flipBuffer = new float[WIDTH * HEIGHT];
  unsigned char *byteBuffer = new unsigned char[WIDTH * HEIGHT * 2]; // 16 bit
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_FLOAT, buffer);
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glReadBuffer(0);

#pragma omp parallel for
  for (int row = 0; row < HEIGHT; row++) {
    memcpy(&flipBuffer[row * WIDTH], &buffer[(HEIGHT - row - 1) * WIDTH], WIDTH * sizeof(float));
  }

#pragma omp parallel for
  for (int j = 0; j < WIDTH * HEIGHT; j++) {
    float d = flipBuffer[j];

    d *= 5000.0f;

    uint16_t bytes = d;
    unsigned char lsb = bytes & 0xff;
    unsigned char msb = bytes >> 8;
    byteBuffer[2 * j + 0] = msb;
    byteBuffer[2 * j + 1] = lsb;
  }

  lodepng::encode(filename, byteBuffer, WIDTH, HEIGHT, LCT_GREY, 16U);
  delete[] buffer;
  delete[] flipBuffer;
  delete[] byteBuffer;
}

void Sphere::saveColorToImage(const std::string &filename) {

}
} // namespace splatting