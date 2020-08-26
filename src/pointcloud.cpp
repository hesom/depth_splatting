#define _USE_MATH_DEFINES

#include "pointcloud.h"

#include <cmath>
#include <future>
#include <thread>

#include <glad/glad.h>
#include <glm/gtc/type_ptr.hpp>
#include <tinyply.h>

#include "splat.frag.h"
#include "splat.vert.h"

#include "utils.h"

namespace splatting {
using namespace tinyply;

PointCloud::PointCloud() {
  // include a single point for debugging purposes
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

PointCloud::PointCloud(const std::vector<Point> &points) {
  m_points = points;

  initBuffers();
  initShaderProgram();
}

PointCloud::PointCloud(const std::string &path) {
  m_points = readPLY(path);
  initBuffers();
  initShaderProgram();
}

PointCloud::~PointCloud() {
  glDeleteProgram(m_program);
  glDeleteBuffers(1, &m_vbo);
  glDeleteBuffers(1, &m_instance_vbo);
  glDeleteVertexArrays(1, &m_vao);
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

  // std::cout << "\t[ply_header] Type: " << (file.is_binary_file() ? "binary" : "ascii") << std::endl;
  // for (const auto &c : file.get_comments())
  //   std::cout << "\t[ply_header] Comment: " << c << std::endl;
  // for (const auto &c : file.get_info())
  //   std::cout << "\t[ply_header] Info: " << c << std::endl;

  // for (const auto &e : file.get_elements()) {
  //   std::cout << "\t[ply_header] element: " << e.name << " (" << e.size << ")" << std::endl;
  //   for (const auto &p : e.properties) {
  //     std::cout << "\t[ply_header] \tproperty: " << p.name << " (type=" << tinyply::PropertyTable[p.propertyType].str
  //               << ")";
  //     if (p.isList)
  //       std::cout << " (list_type=" << tinyply::PropertyTable[p.listType].str << ")";
  //     std::cout << std::endl;
  //   }
  // }

  std::shared_ptr<PlyData> position, normal, color, confidence, radius;

  position = file.request_properties_from_element("vertex", {"x", "y", "z"});
  normal = file.request_properties_from_element("vertex", {"nx", "ny", "nz"});

  color = file.request_properties_from_element("vertex", {"red", "green", "blue"});
  // radius = file.request_properties_from_element("vertex", {"radius"});

  manual_timer read_timer;

  read_timer.start();
  file.read(*file_stream);
  read_timer.stop();

  // const double parsing_time = read_timer.get() / 1000.f;
  // std::cout << "\tparsing " << size_mb << "mb in " << parsing_time << " seconds [" << (size_mb / parsing_time)
  //           << " MBps]" << std::endl;

  if (!position) {
    throw std::runtime_error("No point position in PLY file");
  }
  if (!normal) {
    throw std::runtime_error("No point normal in PLY file");
  }
  if (!color) {
    throw std::runtime_error("No point color in PLY file");
  }
  // if (!radius) {
  //   throw std::runtime_error("No point radius in PLY file");
  // }

  std::vector<Point> points;
  points.resize(position->count);

  std::vector<float3> positions;
  std::vector<float3> normals;
  std::vector<uchar3> colors;
  std::vector<float> confidences;
  // std::vector<float> radii;

  positions.resize(position->count);
  normals.resize(normal->count);
  colors.resize(color->count);
  // confidences.resize(confidence->count);
  // radii.resize(radius->count);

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

  // auto t5 = std::async(std::launch::async, [&]() {
  //   size_t numVerticesBytes = radius->buffer.size_bytes();
  //   std::memcpy(radii.data(), radius->buffer.get(), numVerticesBytes);
  // });

  t1.get();
  t2.get();
  t3.get();
  // t4.get();
  // t5.get();

  float4 covariance1{1.0f, 1.0f, 1.0f, 0.0f};
  float4 covariance2{0.0f, 0.0f, 0.0f, 0.0f};

  Eigen::Matrix3d covar;
  Eigen::Vector3d mean;
  covar << 0.000002, 0.0, 0.0,
            0.0, 0.000003, 0.0,
            0.0, 0.0, 0.00001;
    // covar << 1, 0.0, 0.0,
    //         0.0, 1, 0.0,
    //         0.0, 0.0, 1;
  mean << 0.0, 0.0, 0.0;

  covariance1.x = covar(0,0);
  covariance1.y = covar(1,1);
  covariance1.z = covar(2,2);
  covariance1.w = 0;

  covariance2.x = covar(0,1);
  covariance2.y = covar(0,2);
  covariance2.z = covar(1,2);
  covariance2.w = 0;

  std::vector<float3> noise;
  std::vector<float4> covariances1;
  std::vector<float4> covariances2;
  std::vector<float> radii;
  Eigen::EigenMultivariateNormal<double> noiseGenerator(mean, covar, false);
  noiseGenerator.setSeed(1);

  for(size_t i = 0; i < position->count; i++){
    auto x = positions[i].x;
    Eigen::Matrix3d covar;
    covar << 1e-7 + abs(x)*(0.0000002)/(8.0), 0.0, 0.0,
             0.0, 1e-7 + abs(x)*(0.00002)/(8.0), 0.0,
             0.0, 0.0, 1e-7 + abs(x)*(0.0003)/(8.0);
    noiseGenerator.setCovar(covar);
    auto samples = noiseGenerator.samples(1);
    auto col = samples.col(0);
    
    float3 n;
    n.x = col(0);
    n.y = col(1);
    n.z = col(2);

    float4 covariance1;
    float4 covariance2;

    covariance1.x = covar(0,0);
    covariance1.y = covar(1,1);
    covariance1.z = covar(2,2);
    covariance1.w = 0;

    covariance2.x = covar(0,1);
    covariance2.y = covar(0,2);
    covariance2.z = covar(1,2);
    covariance2.w = 0;

    noise.push_back(n);
    covariances1.push_back(covariance1);
    covariances2.push_back(covariance2);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver;
    solver.compute(covar.inverse());

    auto maxEig = solver.eigenvalues().maxCoeff();

    radii.push_back(maxEig);
  }


  for (size_t i = 0; i < position->count; i++) {
    auto n = noise[i];
    //float4 p_ = float4{positions[i].x+n.x, positions[i].y + n.y, positions[i].z+n.z, 1.0f};
    float4 p_ = float4{positions[i].x, positions[i].y, positions[i].z, 1.0f};
    float4 n_ = float4{normals[i].x, normals[i].y, normals[i].z, 1.0f};
    float4 c_ = float4{colors[i].r / 255.0f, colors[i].g / 255.0f, colors[i].b / 255.0f, 1};
    points[i] = Point{p_, n_, covariances1[i], covariances2[i], c_, 1 /*confidences[i]*/, 1e-2/*radii[i]*/};
  }
  return points;
}

void PointCloud::initBuffers() {
  // build circle
  std::vector<float> vertices{0.0f, 0.0f, 0.0f};
  for (int i = 0; i <= m_fans; i++) {
    float x = radius * static_cast<float>(cos((static_cast<float>(i) / static_cast<float>(m_fans)) * 2.0 * M_PI));
    float y = radius * static_cast<float>(sin((static_cast<float>(i) / static_cast<float>(m_fans)) * 2.0 * M_PI));

    vertices.push_back(x);
    vertices.push_back(y);
    vertices.push_back(0.0f);
  }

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

  glBindVertexArray(0);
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
}

void PointCloud::setUniformVariables(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  glUseProgram(m_program);
  auto modelviewLoc = glGetUniformLocation(m_program, "modelview");
  glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
  auto projectionLoc = glGetUniformLocation(m_program, "projection");
  glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));
}

void PointCloud::render(const glm::mat4 &modelview, const glm::mat4 &projection) const {
  glEnable(GL_CULL_FACE);
  glEnable(GL_DEPTH_TEST);

  glUseProgram(m_program);
  setUniformVariables(modelview, projection);

  glBindVertexArray(m_vao);
  glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());

  glDisable(GL_CULL_FACE);
  glDisable(GL_DEPTH_TEST);
}
} // namespace splatting