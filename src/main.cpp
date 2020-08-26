// defines
#define _USE_MATH_DEFINES

// system headers
#include <fstream>
#include <iostream>
#include <memory>

// dependency headers
#include <GLFW/glfw3.h>
#include <args.hxx>
#include <glad/glad.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/transform.hpp>
#include <tinyply.h>

// internal headers
#include "camera.h"
#include "mesh.h"
#include "pointcloud.h"
#include "pointcloudacc.h"
#include "pointcloudcuda.h"
#include "pointcloudewa.h"
#include "pointcloudmahalanobis.h"
#include "pointcloudpeeling.h"
#include "pointcloudrbf.h"

#include "globalstate.h"
#include "utils.h"

#include "framebufferdiff.h"

// constants

const std::string WINDOW_TITLE = "Depth Splatting";
const unsigned int DEFAULT_NUM_LAYERS = 2;

// camera parameters
const int WIDTH = 1600;
const int HEIGHT = 800;
const float FX = 528.0f;
const float FY = 528.0f;
const float CX = 320.0f;
const float CY = 240.0f;

// clipping planes in m
const float NEAR = 0.01f;
const float FAR = 8.0f;

bool showDiffImage = true;
bool switchMethod = false;
bool calcMSE = false;

void processInput(GLFWwindow *window, Camera &camera, double deltaTime);
void APIENTRY glDebugOutput(GLenum source, GLenum type, unsigned int id, GLenum severity, GLsizei length,
                            const char *message, const void *userParam);

int main(int argc, char **argv) {
  using namespace splatting;

  unsigned int numLayers = DEFAULT_NUM_LAYERS;
  args::ArgumentParser parser("Splatting research program");
  args::Group method(parser, "Specify the rendering method", args::Group::Validators::AtMostOne);
  args::Command basic(method, "basic", "Basic splatting");
  args::Command ewa(method, "ewa", "EWA-like splatting");
  args::Command acc(method, "acc", "novel per-pixel accumulation method");
  args::Command peel(method, "peel", "novel depth peeling method", [&](args::Subparser &parser) {
    args::ValueFlag<unsigned int> layers(parser, "layers", "Number of layers for depth peeling", {"layers", 'l'},
                                         DEFAULT_NUM_LAYERS);
    parser.Parse();
    numLayers = layers.Get();
  });
  args::Command rbf(method, "rbf", "novel radial basis function interpolation", [&](args::Subparser &parser) {
    args::ValueFlag<unsigned int> layers(parser, "layers", "Number of layers for depth peeling", {"layers", 'l'},
                                         DEFAULT_NUM_LAYERS);
    parser.Parse();
    numLayers = layers.Get();
    numLayers = std::max(numLayers, 4U); // rbf method needs at least 4 layers
  });
  args::Command mahalanobis(method, "mahal", "novel mahalanobis distance plane fitting");

  args::Group arguments(parser, "arguments", args::Group::Validators::DontCare, args::Options::Global);
  args::HelpFlag h(arguments, "help", "help", {'h', "help"});
  args::ValueFlag<std::string> path(arguments, "path", "PLY path", {"path"},
                                    std::string("./models/scene0_anim2.ply"));
  args::ValueFlag<std::string> gtPath(arguments, "gtpath", "OBJ path", {"gtpath"},
                                      std::string("./models/fireplace_room.obj"));
  args::ValueFlag<std::string> gtTransform(arguments, "gttransform", "camera.txt path", {"gttransform"},
                                           std::string("./models/camera.txt"));

  parser.RequireCommand(false);

  try {
    parser.ParseCLI(argc, argv);
  } catch (args::Help) {
    std::cout << parser;
  } catch (const args::Error &e) {
    std::cerr << e.what() << std::endl << parser;
    return 1;
  }

  GLFWwindow *window;
  glfwSetErrorCallback([](int error, const char *description) { fprintf(stderr, "Error: %s\n", description); });
  if (!glfwInit()) {
    throw std::runtime_error("Failed to initialize GLFW");
  }

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, true);

  window = glfwCreateWindow(WIDTH, HEIGHT, WINDOW_TITLE.c_str(), nullptr, nullptr);
  if (!window) {
    glfwTerminate();
    throw std::runtime_error("Failed to create window");
  }

  Camera camera;
  glfwSetWindowUserPointer(window, &camera);

  glfwSetCursorPosCallback(window, [](GLFWwindow *window, double xpos, double ypos) {
    Camera *camera = static_cast<Camera *>(glfwGetWindowUserPointer(window));
    static bool firstMouse = true;
    static double lastX;
    static double lastY;
    if (firstMouse) {
      lastX = xpos;
      lastY = ypos;
      firstMouse = false;
    }

    double xoffset = xpos - lastX;
    double yoffset = ypos - lastY;

    lastX = xpos;
    lastY = ypos;

    camera->ProcessMouseMovement(xoffset, yoffset);
  });

  glfwSetKeyCallback(window, [](GLFWwindow *window, int key, int scancode, int action, int mods) {
    if (key == GLFW_KEY_I && action == GLFW_PRESS) {
      showDiffImage = !showDiffImage;
    }
    if (key == GLFW_KEY_RIGHT_BRACKET && action == GLFW_PRESS) {
      switchMethod = true;
    }

    if (key == GLFW_KEY_M && action == GLFW_PRESS) {
      calcMSE = true;
    }

    if (key == GLFW_KEY_O && action == GLFW_PRESS) {
      g_anisotropic = !g_anisotropic;
    }
  });

  glfwSetFramebufferSizeCallback(window,
                                 [](GLFWwindow *window, int width, int height) { glViewport(0, 0, width, height); });

  glfwMakeContextCurrent(window);
  if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
    throw std::runtime_error("Failed to create OpenGL context");
  }
  glfwSwapInterval(0);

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

  glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

  glViewport(0, 0, WIDTH, HEIGHT);
  {
    auto plyPath = path.Get();
    std::unique_ptr<IRenderable> pcl;
    int currMethod = 0;
    if (basic) {
      pcl = std::make_unique<PointCloud>(plyPath);
      currMethod = 0;
    } else if (ewa) {
      pcl = std::make_unique<PointCloudEwa>(plyPath, WIDTH, HEIGHT);
      currMethod = 1;
    } else if (acc) {
      pcl = std::make_unique<PointCloudAcc>(plyPath, WIDTH, HEIGHT);
      currMethod = 2;
    } else if (peel) {
      pcl = std::make_unique<PointCloudPeeling>(plyPath, WIDTH, HEIGHT, numLayers);
      currMethod = 3;
    } else if (rbf) {
      pcl = std::make_unique<PointCloudRBF>(plyPath, WIDTH, HEIGHT, numLayers);
      currMethod = 4;
    } else if (mahalanobis) {
      pcl = std::make_unique<PointCloudMahalanobis>(plyPath, WIDTH, HEIGHT);
      currMethod = 5;
    } else {
      std::vector<Point> testPoints;
      Point p1;
      p1.position = {0.5f, 0.0f, 1.0f};
      p1.color = {255, 0, 0};
      p1.normal = {1.0f, 0.0f, -1.0f};
      p1.confidence = 10.0f;
      p1.radius = 2.0f;
      testPoints.push_back(p1);
      Point p2;
      p2.position = {-0.5f, 0.0f, 1.0f};
      p2.color = {0, 255, 0};
      p2.normal = {-1.0f, 0.0f, -1.0f};
      p2.confidence = 10.0f;
      p2.radius = 2.0f;
      testPoints.push_back(p2);
      // pcl = std::make_unique<PointCloudPeeling>(testPoints, WIDTH, HEIGHT, numLayers);
      // pcl = std::make_unique<PointCloudPeeling>(plyPath, WIDTH, HEIGHT, numLayers);
      pcl = std::make_unique<PointCloud>(plyPath);
      // pcl = std::make_unique<PointCloudCUDA>(plyPath, WIDTH, HEIGHT);
      // pcl = std::make_unique<PointCloudRBF>(plyPath, WIDTH, HEIGHT, 4);
      // pcl = std::make_unique<PointCloudAcc>(plyPath, WIDTH, HEIGHT);
      // pcl = std::make_unique<PointCloudMahalanobis>(plyPath, WIDTH, HEIGHT);
    }

    Mesh mesh("./models/fireplace_room.obj");

    glm::mat4 T;

    std::ifstream inFile;
    inFile.open(gtTransform.Get(), std::ifstream::in);

    inFile >> T[0][0] >> T[0][1] >> T[0][2] >> T[0][3];
    inFile >> T[1][0] >> T[1][1] >> T[1][2] >> T[1][3];
    inFile >> T[2][0] >> T[2][1] >> T[2][2] >> T[2][3];
    inFile >> T[3][0] >> T[3][1] >> T[3][2] >> T[3][3];

    auto coordinateTransform =
        glm::mat4({-1.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f});
    T = glm::transpose(T);
    T = T * coordinateTransform;
    T = glm::inverse(T);

    FrameBufferDifferenceRenderer frameBufferDiffRenderer(WIDTH, HEIGHT);

    double lastFrame = 0.0f;
    while (!glfwWindowShouldClose(window)) {
      int width, height;
      glfwGetFramebufferSize(window, &width, &height);
      auto projection = glm::perspective(glm::radians(60.0f), (float)width / (float)height, NEAR, FAR);
      auto view = camera.GetViewMatrix();
      double currentFrame = glfwGetTime();
      double deltaTime = glfwGetTime() - lastFrame;
      lastFrame = currentFrame;
      int fps = static_cast<int>(1.0f / deltaTime);
      std::string isotropyString = g_anisotropic ? "anisotropic" : "isotropic";
      std::string newTitle = WINDOW_TITLE + " | " + isotropyString + " | " + std::to_string(fps) + "fps";
      glfwSetWindowTitle(window, newTitle.c_str());
      processInput(window, camera, deltaTime);

      if (switchMethod) {
        currMethod = (currMethod + 1) % 3;
        switch (currMethod) {
        case 0:
          pcl = std::make_unique<PointCloud>(plyPath);
          std::cout << "Using method: Basic" << std::endl;
          break;
        case 1:
          pcl = std::make_unique<PointCloudEwa>(plyPath, WIDTH, HEIGHT);
          std::cout << "Using method: EWA" << std::endl;
          break;
        case 2:
          pcl = std::make_unique<PointCloudMahalanobis>(plyPath, WIDTH, HEIGHT);
          std::cout << "Using method: Mahalanobis" << std::endl;
          break;
        default:
          break;
        }
        switchMethod = false;
      }

      glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
      if (showDiffImage) {
        frameBufferDiffRenderer.beginRenderComp();
        pcl->render(view * coordinateTransform, projection);
        frameBufferDiffRenderer.endRenderComp();
        frameBufferDiffRenderer.beginRenderRef();
        mesh.render(view * T, projection);
        frameBufferDiffRenderer.endRenderRef();

        frameBufferDiffRenderer.render();

        if(calcMSE){
          auto x = frameBufferDiffRenderer.computeMSE();
          std::cout << x << std::endl;
          calcMSE = false;
        }
      } else {
        pcl->render(view * coordinateTransform, projection);
      }
      glfwSwapBuffers(window);
      glfwPollEvents();
    }
  }

  glfwTerminate();

  return 0;
}

void processInput(GLFWwindow *window, Camera &camera, double deltaTime) {
  if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
    glfwSetWindowShouldClose(window, true);

  if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
    camera.ProcessKeyboard(FORWARD, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
    camera.ProcessKeyboard(BACKWARD, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
    camera.ProcessKeyboard(LEFT, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
    camera.ProcessKeyboard(RIGHT, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS)
    camera.ProcessKeyboard(UP, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS)
    camera.ProcessKeyboard(DOWN, deltaTime);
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