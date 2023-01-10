// defines
#define _USE_MATH_DEFINES

// system headers
#define _SILENCE_EXPERIMENTAL_FILESYSTEM_DEPRECATION_WARNING
#include <experimental/filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>

// dependency headers
#include <GLFW/glfw3.h>
#include <args.hxx>
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>
#include <glm/gtx/transform.hpp>
#include <tinyply.h>

// internal headers
#include "camera.h"
#include "hash_splatting.h"
#include "lodepng.h"
#include "mesh.h"
#include "pointcloud.h"
#include "pointcloudewa.h"
#include "pointcloudewa_anisotropic.h"
#include "pointcloudmls.h"
#include "sphere.h"

#include "simulator.h"

#include "globalstate.h"
#include "utils.h"

#include "framebufferdiff.h"

// constants

int WIDTH = 640;
int HEIGHT = 480;
float FX = 528.0f;
float FY = 528.0f;
float CX = WIDTH / 2.0f;
float CY = HEIGHT / 2.0f;
float NEAR = 0.01f;
float FAR = 8.0f;

const std::string WINDOW_TITLE = "Depth Splatting";
const std::string EXPERIMENT_NAME = "ablation_dragon";

const float CURVATURE_VIS_STEP = 0.01;
const float DZ_STEP = 0.0005;

bool showDiffImage = false;
bool switchMethod = false;
bool calcMSE = false;
bool takeSnapShot = false;
bool resetCameraToSnapShot = false;
bool resetNextFrame = false;
bool hideMesh = false;
bool saveToFile = false;
bool fusion = false;

void APIENTRY glDebugOutput(GLenum source, GLenum type, unsigned int id, GLenum severity, GLsizei length,
                            const char *message, const void *userParam);

int main(int argc, char **argv) {

  using namespace splatting;
  namespace fs = std::experimental::filesystem;
  g_histThreshold = 4.0f;
  g_histDz = 0.04f;
  float noiseLevel = 1.0f;
  g_drawFarthest = true;
  if(EXPERIMENT_NAME == "ablation_dragon"){
    g_drawFarthest = false;
    noiseLevel = 0.0f;
  }

  std::cout << fs::current_path() << std::endl;

  args::ArgumentParser parser("Splatting research program");
  args::Group method(parser, "Specify the rendering method", args::Group::Validators::AtMostOne);
  args::Command basic(method, "basic", "Basic splatting");
  args::Command ewa(method, "ewa", "EWA-like splatting");
  args::Command mls(method, "mls", "novel anisotropic moving least squares method");

  args::Group arguments(parser, "arguments", args::Group::Validators::DontCare, args::Options::Global);
  args::HelpFlag h(arguments, "help", "help", {'h', "help"});
  args::ValueFlag<std::string> path(arguments, "path", "PLY path", {"path"}, std::string("./models/scene0_anim2.ply"));
  args::ValueFlag<std::string> gtPath(arguments, "gtpath", "OBJ path", {"gtpath"},
                                      std::string("./models/fireplace_room.obj"));
  args::ValueFlag<std::string> gtTransform(arguments, "gttransform", "camera.txt path", {"gttransform"},
                                           std::string("./models/scene0_anim2.camera"));
  args::ValueFlag<std::string> experimentName(arguments, "experiment", "Name of experiment", {"experiment"},
                                              std::string("fireplace_room"));

  parser.RequireCommand(false);

  try {
    parser.ParseCLI(argc, argv);
  } catch (args::Help) {
    std::cout << parser;
  } catch (const args::Error &e) {
    std::cerr << e.what() << std::endl << parser;
    return 1;
  }

  std::string outputDir = "./results/" + EXPERIMENT_NAME;

  GLFWwindow *window;
  glfwSetErrorCallback([](int error, const char *description) { fprintf(stderr, "Error: %s\n", description); });
  if (!glfwInit()) {
    throw std::runtime_error("Failed to initialize GLFW");
  }

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

#ifndef NDEBUG
  glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, true);
#endif

  window = glfwCreateWindow(WIDTH, HEIGHT, WINDOW_TITLE.c_str(), nullptr, nullptr);
  if (!window) {
    glfwTerminate();
    throw std::runtime_error("Failed to create window");
  }

  glfwMakeContextCurrent(window);
  if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
    throw std::runtime_error("Failed to create OpenGL context");
  }

#ifndef NDEBUG
  int flags;
  glGetIntegerv(GL_CONTEXT_FLAGS, &flags);
  if (flags & GL_CONTEXT_FLAG_DEBUG_BIT) {
    glEnable(GL_DEBUG_OUTPUT);
    glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
    glDebugMessageCallback(glDebugOutput, nullptr);
    glDebugMessageControl(GL_DEBUG_SOURCE_API, GL_DEBUG_TYPE_ERROR, GL_DONT_CARE, 0, nullptr, GL_TRUE);
  }
#endif

  // glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
  glViewport(0, 0, WIDTH, HEIGHT);
  {
    std::unique_ptr<IRenderable> mesh;
    Camera camera;

    if (EXPERIMENT_NAME == "ablation_horse") {
      mesh = std::make_unique<Mesh>("./models/fireplace_room.obj");
      camera = Camera(glm::vec3(1.85796, 1.02564, -0.542437));
    } else {
      mesh = std::make_unique<Mesh>("./models/dragon.obj");
      camera = Camera(1.19526, 0.0952782, -0.0745939, 0, 1, 0, 174.594, 0);
    }

    glfwSetWindowUserPointer(window, &camera);

    std::default_random_engine generator;
    generator.seed(1);
    std::normal_distribution<float> distribution_L(0.0f, 0.01f);
    std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);

    glm::mat4 T;

    std::ifstream inFile;
    inFile.open(gtTransform.Get(), std::ifstream::in);

    inFile >> T[0][0] >> T[0][1] >> T[0][2] >> T[0][3];
    inFile >> T[1][0] >> T[1][1] >> T[1][2] >> T[1][3];
    inFile >> T[2][0] >> T[2][1] >> T[2][2] >> T[2][3];
    inFile >> T[3][0] >> T[3][1] >> T[3][2] >> T[3][3];

    const auto coordinateTransform =
        glm::mat4({-1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f});
    T = glm::transpose(T);
    T = T * coordinateTransform;
    T = glm::inverse(T);

    FrameBufferDifferenceRenderer frameBufferDiffRenderer(WIDTH, HEIGHT);
    Simulator sim;
    std::string snapshotString = "snapshots.txt";
    if (EXPERIMENT_NAME == "ablation_dragon") {
      snapshotString = "snapshots_dragon.txt";
    } else if (EXPERIMENT_NAME == "ablation_horse") {
      snapshotString = "snapshots_horse.txt";
    }
    std::ifstream snapshotFile(snapshotString);
    std::vector<glm::mat4> snapshotPoses;
    while (true) {
      glm::mat4 pose;
      for (int i = 0; i < 4; i++) {
        std::string line;
        std::getline(snapshotFile, line);
        std::istringstream iss(line);
        for (int j = 0; j < 4; j++) {
          iss >> pose[i][j];
        }
      }
      snapshotPoses.push_back(pose);
      if (snapshotFile.eof())
        break;
    }

    auto replayPoints = [&](float noiseMultiplicator) {
      auto points = std::vector<Point>();
      if (EXPERIMENT_NAME == "ablation_dragon") {
        for (float x = -0.5; x < 0.5; x += 0.02) {
          for (float y = -0.5; y < 0.5; y += 0.02) {
            for (float z = -0.5; z < 0.5; z += 0.02) {
              Point p{};
              float nx = distribution(generator);
              float ny = distribution(generator);
              float nz = distribution(generator);
              p.position = splatting::float4{nx, ny, nz, 1.0};

              nx = distribution_L(generator);
              ny = distribution_L(generator);
              nz = distribution_L(generator);
              auto n = glm::normalize(glm::vec3(nx, ny, nz));
              p.normal = splatting::float4{n.x, n.y, n.z, 1.0};
              p.radius = 0.01;
              p.color = splatting::float4{1.0, 0.0, 0.0, 1.0};
              p.covariance1 = splatting::float4{1.0, 1.0, 1.0, 1.0};
              p.covariance2 = splatting::float4{1.0, 1.0, 1.0, 1.0};
              p.confidence = 0.01;

              points.push_back(p);
            }
          }
        }
      }
      for (const auto &snapshotPose : snapshotPoses) {
        auto snapshot = sim.getPointsFromDirection(mesh, snapshotPose, noiseMultiplicator);
        points.insert(points.end(), std::make_move_iterator(snapshot.begin()), std::make_move_iterator(snapshot.end()));
      }
      return points;
    };

    glm::mat3 intrinsics = glm::mat3(363.58, 0.0f, 250.32f, 0.0f, 363.53f, 212.55f, 0.0f, 0.0f, 1.0f);

    double lastFrame = 0.0f;
    // const auto projection = glm::perspective(glm::radians(60.0f), (float)WIDTH / (float)HEIGHT, NEAR, FAR);

    // Render at different noise levels
    // std::vector<float> noiseLevels = {0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6};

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

    const auto projection = m;

    const auto view = camera.GetViewMatrix();
    double currentFrame = glfwGetTime();
    double deltaTime = glfwGetTime() - lastFrame;
    lastFrame = currentFrame;
    int fps = static_cast<int>(1.0f / deltaTime);
    std::string isotropyString = g_anisotropic ? "anisotropic" : "isotropic";
    std::string newTitle = WINDOW_TITLE + " | " + isotropyString + " | " + std::to_string(fps) + "fps";
    glfwSetWindowTitle(window, newTitle.c_str());

    auto points = replayPoints(noiseLevel);

    glfwSwapBuffers(window);
    glfwPollEvents();

    auto baseThresh = g_histThreshold;

    auto doExperiment = [=, &mesh, &window](const std::unique_ptr<PointCloud> &pcl, const std::string &methodName,
                                            float histDz, float thresh, bool overlap) {
      g_histThreshold = thresh;
      g_histDz = histDz;
      g_overlappingBins = overlap;
      g_showNormals = false;
      std::stringstream stream;
      stream << std::fixed << std::setprecision(3) << noiseLevel << "_" << std::setprecision(3) << g_histDz << "_"
             << std::setprecision(3) << g_histThreshold;

      std::string outFolderName = outputDir + "/" + stream.str();
      if (!fs::exists(outFolderName)) {
        fs::create_directories(outFolderName);
      }

      glViewport(0, 0, WIDTH, HEIGHT);
      glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
      mesh->render(view, projection);
      mesh->saveDepthToImage(outFolderName + "/gt_depth.png");
      glFinish();
      glfwSwapBuffers(window);
      glfwPollEvents();
      glFinish();
      std::cout << "Rendering " << pcl->getPoints().size() << " points" << std::endl;
      FrameBufferDifferenceRenderer frameBufferDiffRenderer(WIDTH, HEIGHT);
      glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
      frameBufferDiffRenderer.beginRenderComp();
      pcl->render(view, projection);
      frameBufferDiffRenderer.endRenderComp();
      frameBufferDiffRenderer.beginRenderRef();
      mesh->render(view, projection);
      frameBufferDiffRenderer.endRenderRef();

      frameBufferDiffRenderer.render();
      glfwSwapBuffers(window);

      GLubyte *buffer = new GLubyte[WIDTH * HEIGHT * 3];
      glReadPixels(0, 0, WIDTH, HEIGHT, GL_RGB, GL_UNSIGNED_BYTE, buffer);
      GLubyte *flipBuffer = new GLubyte[WIDTH * HEIGHT * 3];
      for (int row = 0; row < HEIGHT; row++) {
        memcpy(&flipBuffer[row * WIDTH * 3], &buffer[(HEIGHT - row - 1) * WIDTH * 3], WIDTH * 3);
      }

      std::string outputFileName = outFolderName + "/" + methodName + "_diff" + (overlap ? "_overlap" : "") + ".png";

      lodepng::encode(outputFileName, flipBuffer, WIDTH, HEIGHT, LCT_RGB, 8U);

      glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
      outputFileName = outFolderName + "/" + methodName + "_depth" + (overlap ? "_overlap" : "") + ".png";
      pcl->render(view, projection);
      glFinish();
      pcl->saveDepthToImage(outputFileName);
      glFinish();
      glfwSwapBuffers(window);
      g_showNormals = true;
      outputFileName = outFolderName + "/" + methodName + "_color" + (overlap ? "_overlap" : "") + ".png";
      pcl->render(view, projection);
      pcl->saveColorToImage(outputFileName);

      delete[] buffer;
      delete[] flipBuffer;
    };

    std::unique_ptr<PointCloud> pcl = std::make_unique<HashSplatting>(points, WIDTH, HEIGHT);
    if(EXPERIMENT_NAME == "ablation_dragon"){
      doExperiment(pcl, "Anisotropic", 0.02f, 1.0f, true);
      doExperiment(pcl, "Anisotropic", 0.02f, 1.0f, false);

      doExperiment(pcl, "Anisotropic", 0.02f, 2.0f, true);
      doExperiment(pcl, "Anisotropic", 0.02f, 2.0f, false);

      doExperiment(pcl, "Anisotropic", 0.02f, 4.0f, true);
      doExperiment(pcl, "Anisotropic", 0.02f, 4.0f, false);

      doExperiment(pcl, "Anisotropic", 0.04f, 1.0f, true);
      doExperiment(pcl, "Anisotropic", 0.04f, 1.0f, false);

      doExperiment(pcl, "Anisotropic", 0.04f, 2.0f, true);
      doExperiment(pcl, "Anisotropic", 0.04f, 2.0f, false);

      doExperiment(pcl, "Anisotropic", 0.04f, 4.0f, true);
      doExperiment(pcl, "Anisotropic", 0.04f, 4.0f, false);
    }else{
      doExperiment(pcl, "Anisotropic", 0.02f, 0.5f, true);
      doExperiment(pcl, "Anisotropic", 0.02f, 0.5f, false);

      doExperiment(pcl, "Anisotropic", 0.02f, 1.0f, true);
      doExperiment(pcl, "Anisotropic", 0.02f, 1.0f, false);

      doExperiment(pcl, "Anisotropic", 0.02f, 2.0f, true);
      doExperiment(pcl, "Anisotropic", 0.02f, 2.0f, false);

      doExperiment(pcl, "Anisotropic", 0.04f, 0.5f, true);
      doExperiment(pcl, "Anisotropic", 0.04f, 0.5f, false);

      doExperiment(pcl, "Anisotropic", 0.04f, 1.0f, true);
      doExperiment(pcl, "Anisotropic", 0.04f, 1.0f, false);

      doExperiment(pcl, "Anisotropic", 0.04f, 2.0f, true);
      doExperiment(pcl, "Anisotropic", 0.04f, 2.0f, false);
    }

  }

  glfwTerminate();

  return 0;
}

void APIENTRY glDebugOutput(GLenum source, GLenum type, unsigned int id, GLenum severity, GLsizei length,
                            const char *message, const void *userParam) {
  // ignore non-significant error/warning codes
  if (id == 131169 || id == 131185 || id == 131218 || id == 131204)
    return;

  std::cout << "---------------" << std::endl;
  std::cout << "Debug message (" << id << "): " << message << std::endl;

  switch (source) {
  case GL_DEBUG_SOURCE_API:
    std::cout << "Source: API";
    break;
  case GL_DEBUG_SOURCE_WINDOW_SYSTEM:
    std::cout << "Source: Window System";
    break;
  case GL_DEBUG_SOURCE_SHADER_COMPILER:
    std::cout << "Source: Shader Compiler";
    break;
  case GL_DEBUG_SOURCE_THIRD_PARTY:
    std::cout << "Source: Third Party";
    break;
  case GL_DEBUG_SOURCE_APPLICATION:
    std::cout << "Source: Application";
    break;
  case GL_DEBUG_SOURCE_OTHER:
    std::cout << "Source: Other";
    break;
  }
  std::cout << std::endl;

  switch (type) {
  case GL_DEBUG_TYPE_ERROR:
    std::cout << "Type: Error";
    break;
  case GL_DEBUG_TYPE_DEPRECATED_BEHAVIOR:
    std::cout << "Type: Deprecated Behaviour";
    break;
  case GL_DEBUG_TYPE_UNDEFINED_BEHAVIOR:
    std::cout << "Type: Undefined Behaviour";
    break;
  case GL_DEBUG_TYPE_PORTABILITY:
    std::cout << "Type: Portability";
    break;
  case GL_DEBUG_TYPE_PERFORMANCE:
    std::cout << "Type: Performance";
    break;
  case GL_DEBUG_TYPE_MARKER:
    std::cout << "Type: Marker";
    break;
  case GL_DEBUG_TYPE_PUSH_GROUP:
    std::cout << "Type: Push Group";
    break;
  case GL_DEBUG_TYPE_POP_GROUP:
    std::cout << "Type: Pop Group";
    break;
  case GL_DEBUG_TYPE_OTHER:
    std::cout << "Type: Other";
    break;
  }
  std::cout << std::endl;

  switch (severity) {
  case GL_DEBUG_SEVERITY_HIGH:
    std::cout << "Severity: high";
    break;
  case GL_DEBUG_SEVERITY_MEDIUM:
    std::cout << "Severity: medium";
    break;
  case GL_DEBUG_SEVERITY_LOW:
    std::cout << "Severity: low";
    break;
  case GL_DEBUG_SEVERITY_NOTIFICATION:
    std::cout << "Severity: notification";
    break;
  }
  std::cout << std::endl;
  std::cout << std::endl;
}