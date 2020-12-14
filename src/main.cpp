// defines
#define _USE_MATH_DEFINES

// system headers
#define _SILENCE_EXPERIMENTAL_FILESYSTEM_DEPRECATION_WARNING
#include <experimental/filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <iterator>
#include <memory>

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
#include "lodepng.h"
#include "mesh.h"
#include "pointcloud.h"
#include "pointcloudewa.h"
#include "pointcloudmls.h"
#include "sphere.h"

#include "simulator.h"

#include "globalstate.h"
#include "utils.h"

#include "framebufferdiff.h"
#include "histogram.h"

#include "kdtree.h"

// constants

const std::string WINDOW_TITLE = "Depth Splatting";

const float CURVATURE_VIS_STEP = 0.5;

bool showDiffImage = false;
bool computeHistogram = false;
bool switchMethod = false;
bool calcMSE = false;
bool takeSnapShot = false;
bool resetCameraToSnapShot = false;
bool resetNextFrame = false;
bool hideMesh = false;
bool saveToFile = false;
bool fusion = false;

void processInput(GLFWwindow *window, Camera &camera, double deltaTime);
void APIENTRY glDebugOutput(GLenum source, GLenum type, unsigned int id, GLenum severity, GLsizei length,
                            const char *message, const void *userParam);

int main(int argc, char **argv) {

  using namespace splatting;
  namespace fs = std::experimental::filesystem;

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

  std::string outputDir = "./results/" + experimentName.Get();
  fs::create_directories(outputDir);
  fs::create_directories(outputDir + "/" + basic.Name());
  fs::create_directories(outputDir + "/" + ewa.Name());
  fs::create_directories(outputDir + "/" + mls.Name() + "_isotropic");
  fs::create_directories(outputDir + "/" + mls.Name() + "_anisotropic");

  std::ofstream csvResult;
  csvResult.open(outputDir + "/errors.csv", std::ios::out);
  if (csvResult.is_open()) {
    csvResult << "Method,Frame,MAE,RMSE\n";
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
    if (key == GLFW_KEY_P && action == GLFW_PRESS) {
      computeHistogram = showDiffImage;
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

    if (key == GLFW_KEY_Y && action == GLFW_PRESS) {
      takeSnapShot = true;
    }

    if (key == GLFW_KEY_R && action == GLFW_PRESS) {
      resetNextFrame = true;
    }

    if (key == GLFW_KEY_H && action == GLFW_PRESS) {
      hideMesh = !hideMesh;
    }

    if (key == GLFW_KEY_T && action == GLFW_PRESS) {
      resetCameraToSnapShot = true;
    }

    if (key == GLFW_KEY_F12 && action == GLFW_PRESS) {
      saveToFile = true;
    }

    if (key == GLFW_KEY_F9 && action == GLFW_PRESS) {
      fusion = !fusion;
    }

    if (key == GLFW_KEY_C && action == GLFW_PRESS) {
      g_colorcodeCurvature = !g_colorcodeCurvature;
    }

    if (key == GLFW_KEY_PAGE_DOWN && action == GLFW_PRESS) {
      g_visCurvatureMax = std::max(g_visCurvatureMax - CURVATURE_VIS_STEP, 0.0f);
    }

    if (key == GLFW_KEY_PAGE_UP && action == GLFW_PRESS) {
      g_visCurvatureMax += CURVATURE_VIS_STEP;
    }

    if (key == GLFW_KEY_UP && action == GLFW_PRESS) {
      g_visCurvatureMin = std::min(g_visCurvatureMin + CURVATURE_VIS_STEP, g_visCurvatureMax);
    }

    if (key == GLFW_KEY_DOWN && action == GLFW_PRESS) {
      g_visCurvatureMin = std::max(g_visCurvatureMin - CURVATURE_VIS_STEP, 0.0f);
    }

    if (key == GLFW_KEY_N && action == GLFW_PRESS) {
      g_showNormals = !g_showNormals;
    }

    if (key == GLFW_KEY_F4 && action == GLFW_PRESS) {
      g_mlsSecondPass = !g_mlsSecondPass;
    }

    if (key == GLFW_KEY_TAB && action == GLFW_PRESS) {
      glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }

    if (key == GLFW_KEY_F5 && action == GLFW_PRESS) {
      g_mlsEpsilon -= 5e-4;
      std::cout << "EPS = " << g_mlsEpsilon << std::endl;
    }

    if (key == GLFW_KEY_F6 && action == GLFW_PRESS) {
      g_mlsEpsilon += 5e-4;
      std::cout << "EPS = " << g_mlsEpsilon << std::endl;
    }

    glfwSetMouseButtonCallback(window, [](GLFWwindow *window, int button, int action, int mods) {
      if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
      }
    });

    if (key == GLFW_KEY_LEFT && action == GLFW_PRESS) {
      g_mlsScaleParam -= 1.0f;
      g_mlsScaleParam = std::max(g_mlsScaleParam, 0.0f);
      std::cout << "Using MLS scaling parameter: " << g_mlsScaleParam << std::endl;
    }

    if (key == GLFW_KEY_RIGHT && action == GLFW_PRESS) {
      g_mlsScaleParam += 1.0f;
      std::cout << "Using MLS scaling parameter: " << g_mlsScaleParam << std::endl;
    }
  });

  glfwSetFramebufferSizeCallback(window,
                                 [](GLFWwindow *window, int width, int height) { glViewport(0, 0, width, height); });

  glfwMakeContextCurrent(window);
  if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) {
    throw std::runtime_error("Failed to create OpenGL context");
  }
  // glfwSwapInterval(0);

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
    std::unique_ptr<PointCloud> pcl;
    int currMethod = 0;
    if (basic) {
      pcl = std::make_unique<PointCloud>(plyPath, WIDTH, HEIGHT);
      currMethod = 0;
    } else if (ewa) {
      pcl = std::make_unique<PointCloudEWA>(plyPath, WIDTH, HEIGHT);
      currMethod = 1;
    } else if (mls) {
      pcl = std::make_unique<PointCloudMLS>(plyPath, WIDTH, HEIGHT);
      currMethod = 2;
    } else {
      pcl = std::make_unique<PointCloud>(std::vector<Point>(), WIDTH, HEIGHT);
    }

    std::unique_ptr<IRenderable> mesh;

    if (experimentName.Get() == "sphere") {
      mesh = std::make_unique<Sphere>(200, 200);
    } else {
      mesh = std::make_unique<Mesh>("./models/" + experimentName.Get() + ".obj");
    }

    pcl = std::make_unique<PointCloud>(std::vector<Point>(), WIDTH, HEIGHT); // init empty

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
    Histogram histogram(WIDTH, HEIGHT, 20);
    /*histogram.useDynamicLimits(false);
    histogram.setLowerLimit(0);
    histogram.setUpperLimit(0.5);*/
    Simulator sim;

    glm::mat3 intrinsics = glm::mat3(363.58, 0.0f, 250.32f, 0.0f, 363.53f, 212.55f, 0.0f, 0.0f, 1.0f);

    // 1.4328 1.3694 -0.3254 0.7608 0.1128 -0.6342 0.0799
    auto translation = glm::translate(glm::vec3(1.4328f, 1.3694f, -0.3254f));
    auto rotation = glm::toMat4(glm::quat(0.0799f, 0.7608f, 0.1128f, -0.6342f));

    auto cam = translation * rotation;
    // auto points = sim.getPointsFromDepthFile("./models/D1_raw/depth/1432915309.135735.png",
    //                                          coordinateTransform * glm::inverse(cam), intrinsics);

    // // 1.0958 1.5543 -0.2509 0.6998 0.2427 -0.6692 0.0601
    // translation = glm::translate(glm::vec3(1.0958f, 1.5543f, -0.2509f));
    // rotation = glm::toMat4(glm::quat(0.0601f, 0.6998f, 0.2427f, -0.6692f));
    // cam = translation * rotation;

    // auto points2 = sim.getPointsFromDepthFile("./models/D1_raw/depth/1432915311.968736.png",
    //                                           coordinateTransform * glm::inverse(cam), intrinsics);

    // // 0.5729 1.1660 -1.5191 -0.1616 -0.1823 0.9629 -0.1157
    // translation = glm::translate(glm::vec3(0.5729f, 1.1660f, -1.5191));
    // rotation = glm::toMat4(glm::quat(-0.1157f, -0.1616f, -0.1823f, 0.9629f));
    // cam = translation * rotation;
    // auto points3 = sim.getPointsFromDepthFile("./models/D1_raw/depth/1432915326.368745.png",
    //                                           coordinateTransform * glm::inverse(cam), intrinsics);

    // points.insert(points.end(), std::make_move_iterator(points3.begin()), std::make_move_iterator(points3.end()));
    // pcl = std::make_unique<PointCloud>(points, WIDTH, HEIGHT);
    // std::cout << pcl->size() << std::endl;

    std::vector<Point> pts(100);
    float px[] = { 0.62f, 0.71f, 0.72f, 0.61f, 0.50f, 0.41f, 0.02f, 0.68f, 0.00f, 0.04f, 0.82f, 0.22f, 0.62f, 0.38f, 0.99f, 0.66f, 0.24f, 0.55f, 0.99f, 0.06f, 0.02f, 0.45f, 0.68f, 0.12f, 0.72f, 0.50f, 0.68f, 0.19f, 0.83f, 0.41f, 0.37f, 0.14f, 0.17f, 0.59f, 0.25f, 0.07f, 0.51f, 0.69f, 0.33f, 0.02f, 0.32f, 0.97f, 0.08f, 0.82f, 0.40f, 0.25f, 1.00f, 0.93f, 0.44f, 0.90f, 0.14f, 0.93f, 0.25f, 0.75f, 0.51f, 0.53f, 0.63f, 0.87f, 0.35f, 0.45f, 0.54f, 0.70f, 0.73f, 0.78f, 0.57f, 0.61f, 0.59f, 0.04f, 0.00f, 0.36f, 0.66f, 0.50f, 0.60f, 0.99f, 0.61f, 0.71f, 0.49f, 0.31f, 0.93f, 0.53f, 0.38f, 0.17f, 0.97f, 0.38f, 0.94f, 0.65f, 0.79f, 0.16f, 0.00f, 0.55f, 0.83f, 0.80f, 0.58f, 0.22f, 0.63f, 0.35f, 0.10f, 0.14f, 0.19f, 0.35f };
    float py[] = { 0.88f, 0.33f, 0.75f, 0.14f, 0.90f, 0.83f, 0.51f, 0.26f, 0.78f, 0.91f, 0.00f, 0.72f, 0.71f, 0.72f, 0.79f, 0.62f, 0.82f, 0.50f, 0.39f, 0.75f, 0.32f, 0.90f, 0.07f, 0.86f, 0.02f, 0.96f, 0.21f, 0.50f, 0.71f, 0.65f, 0.30f, 0.90f, 0.94f, 0.74f, 0.14f, 0.93f, 0.44f, 0.36f, 0.44f, 0.59f, 0.19f, 0.82f, 0.25f, 0.70f, 0.10f, 0.61f, 0.63f, 0.64f, 0.74f, 0.42f, 0.70f, 0.96f, 0.79f, 0.48f, 0.31f, 0.35f, 0.83f, 0.87f, 0.33f, 0.56f, 0.48f, 0.77f, 0.85f, 0.15f, 0.99f, 0.39f, 0.80f, 0.84f, 0.48f, 0.72f, 0.89f, 0.31f, 0.90f, 0.44f, 0.94f, 0.45f, 0.91f, 0.21f, 0.07f, 0.52f, 0.27f, 0.54f, 0.32f, 0.19f, 0.32f, 0.08f, 0.61f, 0.68f, 0.83f, 0.39f, 0.42f, 0.16f, 0.36f, 0.50f, 0.13f, 0.93f, 0.77f, 0.20f, 0.84f, 1.00f };
    float pz[] = { 0.39f, 0.02f, 0.78f, 0.37f, 0.61f, 0.49f, 0.79f, 0.61f, 0.20f, 0.33f, 0.51f, 0.49f, 0.08f, 0.35f, 0.64f, 0.25f, 0.53f, 0.99f, 0.83f, 0.30f, 0.84f, 0.54f, 0.03f, 0.73f, 0.06f, 0.41f, 0.95f, 0.99f, 0.67f, 0.16f, 0.38f, 0.86f, 0.81f, 0.63f, 1.00f, 0.67f, 0.98f, 0.91f, 0.29f, 0.83f, 0.72f, 0.59f, 0.56f, 0.83f, 0.01f, 0.40f, 0.82f, 0.28f, 0.16f, 0.25f, 0.78f, 0.48f, 0.81f, 0.34f, 0.99f, 0.19f, 0.67f, 0.59f, 0.60f, 0.38f, 0.26f, 0.83f, 0.92f, 0.45f, 0.57f, 0.64f, 0.18f, 0.08f, 0.77f, 0.83f, 0.84f, 0.33f, 0.38f, 0.38f, 0.91f, 0.42f, 0.35f, 0.45f, 0.17f, 0.34f, 0.78f, 0.94f, 0.36f, 0.52f, 0.75f, 0.63f, 0.57f, 0.71f, 0.69f, 0.81f, 0.75f, 0.07f, 0.42f, 0.17f, 0.32f, 0.76f, 0.63f, 0.24f, 0.75f, 0.88f };
    for(int i = 0; i < 100; i++) {
      Point p;
      p.position.x = px[i]*100.0f;
      p.position.y = py[i]*100.0f;
      p.position.z = pz[i]*100.0f;
      pts.at(i) = p;
    }
    KdTree tree(pts, 7);

    int numSnapShots = 0;
    Camera snapShotPos = Camera(camera);

    double lastFrame = 0.0f;
    while (!glfwWindowShouldClose(window)) {
      // const auto projection = glm::perspective(glm::radians(60.0f), (float)WIDTH / (float)HEIGHT, NEAR, FAR);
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
      processInput(window, camera, deltaTime);

      if (takeSnapShot) {
        // auto snapshot = sim.getPointsFromDirection(mesh, view, SimulatorNoiseInfo{true, 0.002, 0.0001});
        auto snapshot = sim.getPointsFromDirection(mesh, view);
        auto oldPoints = pcl->getPoints();

        if (fusion) {
          glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
          snapshot = sim.fuseClouds(snapshot, oldPoints);
        } else {
          snapshot.insert(snapshot.end(), std::make_move_iterator(oldPoints.begin()),
                          std::make_move_iterator(oldPoints.end()));
        }
        switch (currMethod) {
        case 0:
          pcl = std::make_unique<PointCloud>(snapshot, WIDTH, HEIGHT);
          break;
        case 1:
          pcl = std::make_unique<PointCloudEWA>(snapshot, WIDTH, HEIGHT);
          break;
        case 2:
          pcl = std::make_unique<PointCloudMLS>(snapshot, WIDTH, HEIGHT);
          break;
        default:
          break;
        }
        if (numSnapShots == 0) {
          snapShotPos = Camera(camera);
        }
        numSnapShots++;
        takeSnapShot = false;
      }

      if (resetNextFrame) {
        pcl = std::make_unique<PointCloud>(std::vector<Point>(), WIDTH, HEIGHT);
        numSnapShots = 0;
        snapShotPos = Camera(camera);
        csvResult.close();
        csvResult.clear();
        csvResult.open(outputDir + "/errors.csv", std::ios::out);
        if (csvResult.is_open()) {
          csvResult << "Method,Frame,MAE,RMSE\n";
        }
        resetNextFrame = false;
      }

      if (resetCameraToSnapShot) {
        camera = Camera(snapShotPos);

        resetCameraToSnapShot = false;
      }

      glViewport(0, 0, WIDTH, HEIGHT);

      if (switchMethod) {
        currMethod = (currMethod + 1) % 3;
        auto points = pcl->getPoints();
        switch (currMethod) {
        case 0:
          pcl = std::make_unique<PointCloud>(points, WIDTH, HEIGHT);
          std::cout << "Using method: Basic" << std::endl;
          break;
        case 1:
          pcl = std::make_unique<PointCloudEWA>(points, WIDTH, HEIGHT);
          std::cout << "Using method: EWA" << std::endl;
          break;
        case 2:
          pcl = std::make_unique<PointCloudMLS>(points, WIDTH, HEIGHT);
          std::cout << "Using method: MLS" << std::endl;
          break;
        default:
          break;
        }
        switchMethod = false;
      }

      glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
      if (showDiffImage) {
        frameBufferDiffRenderer.beginRenderComp();
        pcl->render(view, projection);
        frameBufferDiffRenderer.endRenderComp();
        frameBufferDiffRenderer.beginRenderRef();
        mesh->render(view, projection);
        frameBufferDiffRenderer.endRenderRef();

        frameBufferDiffRenderer.render();

        if (calcMSE) {
          auto x = frameBufferDiffRenderer.computeMAE();
          std::cout << x << std::endl;
          calcMSE = false;
        }

        if (computeHistogram) {
          histogram.beginRenderComp();
          pcl->render(view, projection);
          histogram.endRenderComp();
          histogram.beginRenderRef();
          mesh->render(view, projection);
          histogram.endRenderRef();
          histogram.compute();

          std::vector<float> relativeValues = histogram.getRelativeValues();
          float binWidth = (histogram.getUpperLimit()-histogram.getLowerLimit())/histogram.getBinCount();
          for(int i = 0; i < histogram.getBinCount(); i++) {
            std::cout << std::setw(2) << std::setprecision(3) << std::fixed << (histogram.getLowerLimit()+i*binWidth);
            std::cout << " - ";
            std::cout << std::setw(2) << std::setprecision(3) << std::fixed << (histogram.getLowerLimit()+(i+1)*binWidth);
            std::cout << ": (";
            std::cout << std::setw(7) << std::setprecision(0) << std::right << histogram.getAbsoluteValues().at(i);
            std::cout << ") ";
            for(int j = 0; j < ceilf(relativeValues.at(i)*10); j++) {
              std::cout << "=";
            }
            for(int j = 0; j < 10-ceilf(relativeValues.at(i)*10); j++) {
              std::cout << "-";
            }
            std::cout << "\n";
          }
          std::cout << std::endl;
          computeHistogram = false;
        }

      } else {
        if (!hideMesh) {
          mesh->render(view, projection);
        } else {
          pcl->render(view, projection);
        }
      }

      if (saveToFile) {

        if (numSnapShots <= 1) {
          mesh->saveDepthToImage(outputDir + "/groundtruth.png");
        }

        GLubyte *buffer = new GLubyte[WIDTH * HEIGHT * 3];
        glReadPixels(0, 0, WIDTH, HEIGHT, GL_RGB, GL_UNSIGNED_BYTE, buffer);

        GLubyte *flipBuffer = new GLubyte[WIDTH * HEIGHT * 3];
        for (int row = 0; row < HEIGHT; row++) {
          memcpy(&flipBuffer[row * WIDTH * 3], &buffer[(HEIGHT - row - 1) * WIDTH * 3], WIDTH * 3);
        }

        std::string methodName = "";
        switch (currMethod) {
        case 0:
          methodName = basic.Name();
          break;
        case 1:
          methodName = ewa.Name();
          break;
        case 2:
          methodName = g_anisotropic ? mls.Name() + "_anisotropic" : mls.Name() + "_isotropic";
          break;
        }
        std::string outputFileName =
            outputDir + "/" + methodName + "/" + "diff" + std::to_string(numSnapShots) + ".png";

        lodepng::encode(outputFileName, flipBuffer, WIDTH, HEIGHT, LCT_RGB, 8U);

        outputFileName = outputDir + "/" + methodName + "/" + "frame" + std::to_string(numSnapShots) + ".png";
        pcl->saveDepthToImage(outputFileName);

        auto mse = frameBufferDiffRenderer.computeMSE();
        auto mae = frameBufferDiffRenderer.computeMAE();
        auto rmse = frameBufferDiffRenderer.computeRMSE();

        if (csvResult.is_open()) {
          csvResult << methodName << "," << numSnapShots << "," << mae << "," << rmse << "\n";
        }

        delete[] buffer;
        delete[] flipBuffer;

        saveToFile = false;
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