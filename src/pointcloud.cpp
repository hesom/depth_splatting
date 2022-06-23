#define _USE_MATH_DEFINES

#include "pointcloud.h"

#include "globalstate.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <random>
#include <thread>

#include <glad/glad.h>
#include <glm/gtc/type_ptr.hpp>
#include <tinyply.h>
#define TINYCOLORMAP_WITH_GLM
#include <tinycolormap.hpp>

#include "splat.frag.h"
#include "splat.vert.h"
#include "tangentframe.geom.h"

#include "lodepng.h"

#include "utils.h"

namespace splatting {
using namespace tinyply;

PointCloud::PointCloud() : PointCloud(640, 480) {}

PointCloud::PointCloud(int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  // include a single point for debugging purposes
  Point p;
  p.position = {1.0f, 1.0f, -10.0f};
  p.normal = {0.0f, 0.0f, 1.0f};
  p.color = {255, 0, 0};
  p.confidence = 1;
  p.radius = 1.0f;

  m_points = {p};
}

PointCloud::PointCloud(const std::vector<Point> &points, int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = points;

  initBuffers();
  initShaderProgram();
}

PointCloud::PointCloud(const std::string &path, int fbWidth, int fbHeight)
    : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight) {
  m_points = readPLY(path);
  initBuffers();
  initShaderProgram();
}

PointCloud::~PointCloud() {
  glDeleteProgram(m_program);
  glDeleteProgram(m_tangentFrameProgram);
  glDeleteBuffers(1, &m_vbo);
  glDeleteBuffers(1, &m_instance_vbo);
  glDeleteBuffers(1, &m_dummVbo);
  glDeleteVertexArrays(1, &m_vao);
  glDeleteVertexArrays(1, &m_pointVao);

  glDeleteFramebuffers(1, &m_saveFbo);
  glDeleteTextures(1, &m_saveDepthTexture);
  glDeleteTextures(1, &m_saveColorTexture);
  glDeleteTextures(1, &m_cmapTex);
}

std::vector<Point> PointCloud::readPLY(const std::string &path) {
  std::unique_ptr<std::istream> file_stream;
  std::vector<uint8_t> byte_buffer;
  byte_buffer = read_file_binary(path);
  file_stream.reset(new memory_stream((char *)byte_buffer.data(), byte_buffer.size()));

  if (!file_stream || file_stream->fail())
    throw std::runtime_error("file_stream failed to open " + path);

  file_stream->seekg(0, std::ios::end);
  const float size_mb = file_stream->tellg() * float(1e-6);
  file_stream->seekg(0, std::ios::beg);

  PlyFile file;
  file.parse_header(*file_stream);

  std::cout << "\t[ply_header] Type: " << (file.is_binary_file() ? "binary" : "ascii") << std::endl;
  for (const auto &c : file.get_comments())
    std::cout << "\t[ply_header] Comment: " << c << std::endl;
  for (const auto &c : file.get_info())
    std::cout << "\t[ply_header] Info: " << c << std::endl;

  for (const auto &e : file.get_elements()) {
    std::cout << "\t[ply_header] element: " << e.name << " (" << e.size << ")" << std::endl;
    for (const auto &p : e.properties) {
      std::cout << "\t[ply_header] \tproperty: " << p.name << " (type=" << tinyply::PropertyTable[p.propertyType].str
                << ")";
      if (p.isList)
        std::cout << " (list_type=" << tinyply::PropertyTable[p.listType].str << ")";
      std::cout << std::endl;
    }
  }

  std::shared_ptr<PlyData> position, normal, color, confidence, radius;

  try{
    position = file.request_properties_from_element("vertex", {"x", "y", "z"});
    normal = file.request_properties_from_element("vertex", {"nx", "ny", "nz"});

    color = file.request_properties_from_element("vertex", {"red", "green", "blue"});
    radius = file.request_properties_from_element("vertex", {"radius"});
  }catch(std::exception e){

  }


  manual_timer read_timer;

  read_timer.start();
  file.read(*file_stream);
  read_timer.stop();

  const double parsing_time = read_timer.get() / 1000.f;
  std::cout << "\tparsing " << size_mb << "mb in " << parsing_time << " seconds [" << (size_mb / parsing_time)
             << " MBps]" << std::endl;

  if (!position) {
    throw std::runtime_error("No point position in PLY file");
  }
  if (!normal) {
    throw std::runtime_error("No point normal in PLY file");
  }
  if (!color) {
    throw std::runtime_error("No point color in PLY file");
  }

  std::vector<Point> points;
  points.resize(position->count);

  std::vector<float3> positions;
  std::vector<float3> normals;
  std::vector<uchar3> colors;
  std::vector<float> confidences;
  std::vector<float> radii;

  positions.resize(position->count);
  normals.resize(normal->count);
  colors.resize(color->count);
  // confidences.resize(confidence->count);
  radii.resize(position->count);

  auto t1 = std::async(std::launch::async, [&]() {
    size_t numVerticesBytes = position->buffer.size_bytes();
    std::memcpy(positions.data(), position->buffer.get(), numVerticesBytes);
    std::transform(positions.begin(), positions.end(), positions.begin(), [](float3 position) {
      return float3{position.x, position.y, position.z};
    });
  });

  auto t2 = std::async(std::launch::async, [&]() {
    size_t numVerticesBytes = normal->buffer.size_bytes();
    std::memcpy(normals.data(), normal->buffer.get(), numVerticesBytes);
    std::transform(normals.begin(), normals.end(), normals.begin(), [](float3 normal) {
      return float3{normal.x, normal.y, normal.z};
    });
  });

  auto t3 = std::async(std::launch::async, [&]() {
    size_t numVerticesBytes = color->buffer.size_bytes();
    std::memcpy(colors.data(), color->buffer.get(), numVerticesBytes);
  });

  // auto t4 = std::async(std::launch::async, [&]() {
  //   size_t numVerticesBytes = confidence->buffer.size_bytes();
  //   std::memcpy(confidences.data(), confidence->buffer.get(), numVerticesBytes);
  // });

  if(!radius){
    std::fill(radii.begin(), radii.end(), 0.01);
  }else{
    auto t5 = std::async(std::launch::async, [&]() {
      size_t numVerticesBytes = radius->buffer.size_bytes();
      std::memcpy(radii.data(), radius->buffer.get(), numVerticesBytes);
    });
    t5.get();
  }

  t1.get();
  t2.get();
  t3.get();
  // t4.get();

  std::default_random_engine generator;
  generator.seed(1);

  float maxX, maxY, maxZ, maxR;

  for (size_t i = 0; i < position->count; i++) {
    glm::vec3 pos = glm::vec3(positions[i].x, positions[i].y, positions[i].z);
    auto viewdir = normalize(pos);
    float x = -pos.x;
    float y = -pos.y;
    float z = std::max(abs(pos.z), 0.8f);
    float sigma_L = (abs(z) / 528.0f) * 0.8f;
    float sigma_z = 0.0012f + 0.0019f * pow(abs(z) - 0.4f, 2);
    std::normal_distribution<float> distribution_L(0.0f, sigma_L);
    std::normal_distribution<float> distribution_z(0.0f, sigma_z);

    glm::mat3 sigma = glm::mat3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    glm::mat3 V = glm::mat3(glm::lookAt(glm::vec3(0.0f, 0.0f, 0.0f), pos, glm::vec3(0.0f, 0.0f, 1.0f)));

    sigma = sigma * sigma;

    sigma = glm::transpose(V) * sigma * V;

    float4 covariance1;
    float4 covariance2;

    float minUncertainty = std::min(pow(sigma_L, 2), pow(sigma_z, 2));
    float maxUncertainty = std::max(pow(sigma_L, 2), pow(sigma_z, 2));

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

    maxX = std::max(std::abs(positions[i].x), maxX);
    maxY = std::max(std::abs(positions[i].y), maxY);
    maxZ = std::max(std::abs(positions[i].z), maxZ);
    maxR = std::max(radii[i], maxR);

    float4 p_ =
        float4{positions[i].x + viewdir.x * nx, positions[i].y + viewdir.y * ny, positions[i].z + viewdir.z * nz, 1.0f};
    // float4 p_ = float4{positions[i].x, positions[i].y, positions[i].z, 1.0f};
    float4 n_ = float4{normals[i].x, normals[i].y, normals[i].z, 1.0f};
    float4 c_ = float4{colors[i].r / 255.0f, colors[i].g / 255.0f, colors[i].b / 255.0f, 1};
    points[i] = Point{
        {positions[i].x, positions[i].y, positions[i].z}, n_, covariance1, covariance2, c_, {1.0, 1.0, 1.0, 1.0}, {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f}, 1 /*confidences[i]*/, 2*radii[i]};
  }

  std::cout << "(" << maxX << ", " << maxY << ", " << maxZ << ", " << maxR << ")" << std::endl; 
  return points;
}

void PointCloud::initBuffers() {
  // build circle
  // std::vector<float> vertices{0.0f, 0.0f, 0.0f};
  // for (int i = 0; i <= m_fans; i++) {
  //   float x = radius * static_cast<float>(cos((static_cast<float>(i) / static_cast<float>(m_fans)) * 2.0 * M_PI));
  //   float y = radius * static_cast<float>(sin((static_cast<float>(i) / static_cast<float>(m_fans)) * 2.0 * M_PI));

  //   vertices.push_back(x);
  //   vertices.push_back(y);
  //   vertices.push_back(0.0f);
  // }

  std::vector<float> vertices{
    -1.0, 1.0, 0.0,
    1.0, -1.0, 0.0,
    1.0, 1.0, 0.0,
    -1.0, 1.0, 0.0,
    -1.0, -1.0, 0.0,
    1.0, -1.0, 0.0,
  };

  glGenVertexArrays(1, &m_vao);
  glBindVertexArray(m_vao);

  // upload circle
  glGenBuffers(1, &m_instance_vbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_instance_vbo);
  glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);

  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), reinterpret_cast<void *>(0));
  glEnableVertexAttribArray(0);

  // upload per-point data
  glGenBuffers(1, &m_vbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_vbo);
  // store everything in the same buffer
  glBufferData(GL_ARRAY_BUFFER, m_points.size() * sizeof(Point), m_points.data(), GL_STATIC_DRAW);

  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, position)));
  glEnableVertexAttribArray(1);
  glVertexAttribDivisor(1, 1);

  glVertexAttribPointer(2, 3, GL_FLOAT, GL_TRUE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, normal)));
  glEnableVertexAttribArray(2);
  glVertexAttribDivisor(2, 1);

  glVertexAttribPointer(3, 3, GL_FLOAT, GL_TRUE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, color)));
  glEnableVertexAttribArray(3);
  glVertexAttribDivisor(3, 1);

  glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, radius)));
  glEnableVertexAttribArray(4);
  glVertexAttribDivisor(4, 1);

  glVertexAttribPointer(5, 4, GL_FLOAT, GL_FALSE, sizeof(Point),
                        reinterpret_cast<void *>(offsetof(Point, covariance1)));
  glEnableVertexAttribArray(5);
  glVertexAttribDivisor(5, 1);

  glVertexAttribPointer(6, 4, GL_FLOAT, GL_FALSE, sizeof(Point),
                        reinterpret_cast<void *>(offsetof(Point, covariance2)));
  glEnableVertexAttribArray(6);
  glVertexAttribDivisor(6, 1);

  glVertexAttribPointer(7, 2, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, curvature)));
  glEnableVertexAttribArray(7);
  glVertexAttribDivisor(7, 1);

  glVertexAttribPointer(8, 4, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, e1)));
  glEnableVertexAttribArray(8);
  glVertexAttribDivisor(8, 1);

  glVertexAttribPointer(9, 1, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void*>(offsetof(Point, gradIntensity)));
  glEnableVertexAttribArray(9);
  glVertexAttribDivisor(9, 1);

  glVertexAttribPointer(10, 1, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void*>(offsetof(Point, gradSlope)));
  glEnableVertexAttribArray(10);
  glVertexAttribDivisor(10, 1);

  glVertexAttribPointer(11, 4, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void*>(offsetof(Point, cameraPos)));
  glEnableVertexAttribArray(11);
  glVertexAttribDivisor(11, 1);

  glBindVertexArray(0);

  glGenVertexArrays(1, &m_pointVao);
  glBindVertexArray(m_pointVao);

  glGenBuffers(1, &m_dummVbo);
  glBindBuffer(GL_ARRAY_BUFFER, m_dummVbo);
  std::vector<float> dummData(m_points.size());
  glBufferData(GL_ARRAY_BUFFER, dummData.size() * sizeof(float), dummData.data(), GL_STATIC_DRAW);
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), reinterpret_cast<void *>(0));
  glEnableVertexAttribArray(0);

  glBindBuffer(GL_ARRAY_BUFFER, m_vbo);

  glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, position)));
  glEnableVertexAttribArray(1);

  glVertexAttribPointer(2, 3, GL_FLOAT, GL_TRUE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, normal)));
  glEnableVertexAttribArray(2);

  glVertexAttribPointer(3, 3, GL_FLOAT, GL_TRUE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, color)));
  glEnableVertexAttribArray(3);

  glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, radius)));
  glEnableVertexAttribArray(4);

  glVertexAttribPointer(5, 4, GL_FLOAT, GL_FALSE, sizeof(Point),
                        reinterpret_cast<void *>(offsetof(Point, covariance1)));
  glEnableVertexAttribArray(5);

  glVertexAttribPointer(6, 4, GL_FLOAT, GL_FALSE, sizeof(Point),
                        reinterpret_cast<void *>(offsetof(Point, covariance2)));
  glEnableVertexAttribArray(6);

  glVertexAttribPointer(7, 2, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, curvature)));
  glEnableVertexAttribArray(7);

  glVertexAttribPointer(8, 4, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void *>(offsetof(Point, e1)));
  glEnableVertexAttribArray(8);

  glVertexAttribPointer(9, 1, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void*>(offsetof(Point, gradIntensity)));
  glEnableVertexAttribArray(9);

  glVertexAttribPointer(10, 1, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void*>(offsetof(Point, gradSlope)));
  glEnableVertexAttribArray(10);

  glVertexAttribPointer(11, 4, GL_FLOAT, GL_FALSE, sizeof(Point), reinterpret_cast<void*>(offsetof(Point, cameraPos)));
  glEnableVertexAttribArray(11);

  glBindVertexArray(0);

  glGenTextures(1, &m_saveDepthTexture);
  glBindTexture(GL_TEXTURE_2D, m_saveDepthTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, m_frameBufferWidth, m_frameBufferHeight);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glGenTextures(1, &m_saveColorTexture);
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, WIDTH, HEIGHT);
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

  std::vector<float> cmap;
  const int numSamples = 1000;
  for (int i = 0; i < numSamples; i++) {
    auto color =
        tinycolormap::GetColor(double(i) / double(numSamples), tinycolormap::ColormapType::Magma).ConvertToGLM();
    cmap.push_back(color.r);
    cmap.push_back(color.g);
    cmap.push_back(color.b);
  }

  glGenTextures(1, &m_cmapTex);
  glBindTexture(GL_TEXTURE_1D, m_cmapTex);
  glTexImage1D(GL_TEXTURE_1D, 0, GL_RGB32F, cmap.size() / 3, 0, GL_RGB, GL_FLOAT, cmap.data());
  glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
}

std::string PointCloud::getVertexShaderSource() const { return SPLAT_VERT_STR; }

std::string PointCloud::getFragmentShaderSource() const { return SPLAT_FRAG_STR; }

std::string PointCloud::getGeometryShaderSource() const { return ""; }

void PointCloud::initShaderProgram() {
  auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
  auto vertexSourceStr = this->getVertexShaderSource();
  const char *vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  auto fragmentSourceStr = this->getFragmentShaderSource();
  const char *fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_program = glCreateProgram();
  glAttachShader(m_program, vertexShader);
  glAttachShader(m_program, fragmentShader);

  // geometry shader is optional but we still have to account for it in case a
  // class inherits from this class
  auto geometrySource = this->getGeometryShaderSource();
  GLuint geometryShader = 0;
  if (geometrySource != "") {
    geometryShader = glCreateShader(GL_GEOMETRY_SHADER);
    const char *geometrySource_c = geometrySource.c_str();
    glShaderSource(geometryShader, 1, &geometrySource_c, nullptr);
    glCompileShader(geometryShader);
    if (!checkShader(geometryShader, GL_GEOMETRY_SHADER)) {
      throw std::runtime_error("Geometry shader compilation failed");
    }
    glAttachShader(m_program, geometryShader);
  }

  glLinkProgram(m_program);

  if (!checkProgram(m_program)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_program, vertexShader);
  glDetachShader(m_program, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);
  if (geometrySource != "") {
    glDetachShader(m_program, geometryShader);
    glDeleteShader(geometryShader);
  }

  glUseProgram(m_program);
  glUniform1i(glGetUniformLocation(m_program, "cmapTex"), 0);
  glUseProgram(0);

  vertexShader = glCreateShader(GL_VERTEX_SHADER);
  vertexSourceStr = SPLAT_VERT_STR;
  vertexSource = vertexSourceStr.c_str();
  glShaderSource(vertexShader, 1, &vertexSource, nullptr);
  glCompileShader(vertexShader);
  if (!checkShader(vertexShader, GL_VERTEX_SHADER)) {
    throw std::runtime_error("Vertex shader compilation failed");
  }

  fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
  fragmentSourceStr = SPLAT_FRAG_STR;
  fragmentSource = fragmentSourceStr.c_str();
  glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
  glCompileShader(fragmentShader);
  if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER)) {
    throw std::runtime_error("Fragment shader compilation failed");
  }

  m_tangentFrameProgram = glCreateProgram();
  glAttachShader(m_tangentFrameProgram, vertexShader);
  glAttachShader(m_tangentFrameProgram, fragmentShader);

  geometrySource = TANGENTFRAME_GEOM_STR;
  geometryShader = glCreateShader(GL_GEOMETRY_SHADER);
  const char *geometrySource_c = geometrySource.c_str();
  glShaderSource(geometryShader, 1, &geometrySource_c, nullptr);
  glCompileShader(geometryShader);
  if (!checkShader(geometryShader, GL_GEOMETRY_SHADER)) {
    throw std::runtime_error("Geometry shader compilation failed");
  }
  glAttachShader(m_tangentFrameProgram, geometryShader);

  glLinkProgram(m_tangentFrameProgram);

  if (!checkProgram(m_tangentFrameProgram)) {
    throw std::runtime_error("Shader program linking failed");
  }

  glDetachShader(m_tangentFrameProgram, vertexShader);
  glDetachShader(m_tangentFrameProgram, fragmentShader);
  glDeleteShader(vertexShader);
  glDeleteShader(fragmentShader);
  if (geometrySource != "") {
    glDetachShader(m_tangentFrameProgram, geometryShader);
    glDeleteShader(geometryShader);
  }

  glUseProgram(m_tangentFrameProgram);
  glUniform1i(glGetUniformLocation(m_tangentFrameProgram, "cmapTex"), 0);
  glUseProgram(0);
}

void PointCloud::setUniformVariables(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  glUseProgram(m_program);
  auto modelviewLoc = glGetUniformLocation(m_program, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  auto projectionLoc = glGetUniformLocation(m_program, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));
}

void PointCloud::render(const glm::mat4 &modelview, const glm::mat4 &projection) {
  glEnable(GL_CULL_FACE);
  glEnable(GL_DEPTH_TEST);

  {
    GLuint program = m_program;
    glUseProgram(program);

    auto modelviewLoc = glGetUniformLocation(program, "modelview");
    glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
    auto projectionLoc = glGetUniformLocation(program, "projection");
    glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));
    auto colormapLoc = glGetUniformLocation(program, "colormapCurvature");
    glUniform1i(colormapLoc, g_colorcodeCurvature);
    auto curvMinLoc = glGetUniformLocation(program, "curvatureMin");
    glUniform1f(curvMinLoc, g_visCurvatureMin);
    auto curvMaxLoc = glGetUniformLocation(program, "curvatureMax");
    glUniform1f(curvMaxLoc, g_visCurvatureMax);
    auto normalLoc = glGetUniformLocation(program, "showNormals");
    glUniform1i(normalLoc, g_showNormals);
    auto edgeRemovalLoc = glGetUniformLocation(program, "edgeRemoval");
    glUniform1i(edgeRemovalLoc, g_edgeRemoval);
    auto edgeThresholdLoc = glGetUniformLocation(program, "edgeThreshold");
    glUniform1f(edgeThresholdLoc, g_edgeThreshold);
    auto lightLoc = glGetUniformLocation(program, "lightPos");
    auto L = modelview * glm::vec4(lightPos, 1.0);
    glUniform3fv(lightLoc, 1, glm::value_ptr(L));

    if(not g_glPoints)
    {
      glBindVertexArray(m_vao);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 6, m_points.size());
    }else{
      glBindVertexArray(m_pointVao);
      glDrawArrays(GL_POINTS, 0, m_points.size());
    }
  }

  // {
  //   glLineWidth(2.0f);

  //   GLuint program = m_tangentFrameProgram;
  //   glUseProgram(program);

  //   auto modelviewLoc = glGetUniformLocation(program, "modelview");
  //   glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  //   auto projectionLoc = glGetUniformLocation(program, "projection");
  //   glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));
  //   auto colormapLoc = glGetUniformLocation(program, "colormapCurvature");
  //   glUniform1i(colormapLoc, g_colorcodeCurvature);
  //   auto curvMinLoc = glGetUniformLocation(program, "curvatureMin");
  //   glUniform1f(curvMinLoc, g_visCurvatureMin);
  //   auto curvMaxLoc = glGetUniformLocation(program, "curvatureMax");
  //   glUniform1f(curvMaxLoc, g_visCurvatureMax);
  //   auto normalLoc = glGetUniformLocation(program, "showNormals");
  //   glUniform1i(normalLoc, g_showNormals);

  //   glBindVertexArray(m_pointVao);
  //   glDrawArrays(GL_POINTS, 0, m_points.size());

  //   glLineWidth(1.0f);
  // }

  glDisable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST);

  m_lastModelview = modelview;
  m_lastProjection = projection;
}

void PointCloud::saveDepthToImage(const std::string &filename) {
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

    d *= 1000.0f;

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

void PointCloud::saveColorToImage(const std::string &filename) {
  glBindFramebuffer(GL_FRAMEBUFFER, m_saveFbo);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  this->render(m_lastModelview, m_lastProjection);

  float *buffer = new float[WIDTH * HEIGHT*3];
  float *flipBuffer = new float[WIDTH * HEIGHT*3];
  unsigned char *byteBuffer = new unsigned char[WIDTH * HEIGHT*3]; // 3*8 bit
  glBindTexture(GL_TEXTURE_2D, m_saveColorTexture);
  glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_FLOAT, buffer);
  glBindTexture(GL_TEXTURE_2D, 0);
  glBindFramebuffer(GL_FRAMEBUFFER, g_renderTarget);
  glReadBuffer(0);

#pragma omp parallel for
  for (int row = 0; row < HEIGHT; row++) {
    memcpy(&flipBuffer[row * WIDTH*3], &buffer[(HEIGHT - row - 1) * WIDTH*3], WIDTH * sizeof(float)*3);
  }

#pragma omp parallel for
  for (int j = 0; j < WIDTH * HEIGHT * 3; j++) {
    float d = flipBuffer[j] * 255.0;

    uint8_t bytes = d;
    byteBuffer[j] = bytes;
  }

  lodepng::encode(filename, byteBuffer, WIDTH, HEIGHT, LCT_RGB);
  delete[] buffer;
  delete[] flipBuffer;
  delete[] byteBuffer;
}
} // namespace splatting