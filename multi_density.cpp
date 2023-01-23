// defines
#define _USE_MATH_DEFINES

// system headers
#define _SILENCE_EXPERIMENTAL_FILESYSTEM_DEPRECATION_WARNING
#include <experimental/filesystem>
#include <fstream>
#include <iostream>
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
#include "hash_splatting.h"
#include "histogram_splatting.h"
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

#include "frustum.h"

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
const std::string EXPERIMENT_NAME = "multi_density";

const float CURVATURE_VIS_STEP = 0.01;
const float DZ_STEP = 0.005;

bool showDiffImage = false;
bool switchMethod = false;
bool calcMSE = false;
bool takeSnapShot = false;
bool resetCameraToSnapShot = false;
bool resetNextFrame = false;
bool hideMesh = false;
bool saveToFile = false;
bool fusion = false;
bool switchDensity = false;
int densityFactor = 1;

void processInput(GLFWwindow *window, Camera &camera, double deltaTime);
void APIENTRY glDebugOutput(GLenum source, GLenum type, unsigned int id, GLenum severity, GLsizei length,
                            const char *message, const void *userParam);

int main(int argc, char **argv) {

  using namespace splatting;
  namespace fs = std::experimental::filesystem;
  g_histThreshold = 1.0f;
  g_drawFarthest = false;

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
  fs::create_directories(outputDir + "/" + "hash");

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

#ifndef NDEBUG
  glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, true);
#endif

  window = glfwCreateWindow(WIDTH, HEIGHT, WINDOW_TITLE.c_str(), nullptr, nullptr);
  if (!window) {
    glfwTerminate();
    throw std::runtime_error("Failed to create window");
  }

  // glfwSetCursorPosCallback(window, [](GLFWwindow *window, double xpos, double ypos) {
  //   Camera *camera = static_cast<Camera *>(glfwGetWindowUserPointer(window));
  //   static bool firstMouse = true;
  //   static double lastX;
  //   static double lastY;
  //   if (firstMouse) {
  //     lastX = xpos;
  //     lastY = ypos;
  //     firstMouse = false;
  //   }

  //   double xoffset = xpos - lastX;
  //   double yoffset = ypos - lastY;

  //   lastX = xpos;
  //   lastY = ypos;

  //   camera->ProcessMouseMovement(xoffset, yoffset);
  // });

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
      g_overlappingBins = !g_overlappingBins;
      std::cout << "g_overlappingBins " << g_overlappingBins << std::endl;
    }

    if (key == GLFW_KEY_Y && action == GLFW_PRESS) {
      takeSnapShot = true;
    }

    if (key == GLFW_KEY_K && action == GLFW_PRESS) {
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

    if (key == GLFW_KEY_C && action == GLFW_PRESS) {
      g_colorcodeCurvature = !g_colorcodeCurvature;
    }

    if (key == GLFW_KEY_PAGE_DOWN && action == GLFW_PRESS) {
      g_visCurvatureMax = std::max(g_visCurvatureMax - CURVATURE_VIS_STEP, 0.0f);
      std::cout << "g_visCurvatureMax: " << g_visCurvatureMax << std::endl;
    }

    if (key == GLFW_KEY_PAGE_UP && action == GLFW_PRESS) {
      g_visCurvatureMax += CURVATURE_VIS_STEP;
      std::cout << "g_visCurvatureMax: " << g_visCurvatureMax << std::endl;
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

    if (key == GLFW_KEY_F1 && action == GLFW_PRESS) {
      g_histDz -= DZ_STEP;
      g_histDz = glm::max(g_histDz, 0.0f);
      std::cout << "g_histDz: " << g_histDz << std::endl;
    }

    if (key == GLFW_KEY_F2 && action == GLFW_PRESS) {
      g_histDz += DZ_STEP;
      std::cout << "g_histDz: " << g_histDz << std::endl;
    }

    if (key == GLFW_KEY_F3 && action == GLFW_PRESS) {
      if (g_histThreshold != 0)
        g_histThreshold -= 0.1;
      std::cout << "g_histThreshold: " << g_histThreshold << std::endl;
    }

    if (key == GLFW_KEY_F4 && action == GLFW_PRESS) {
      g_histThreshold += 0.1;
      std::cout << "g_histThreshold: " << g_histThreshold << std::endl;
    }

    if (key == GLFW_KEY_TAB && action == GLFW_PRESS) {
      glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }

    if (key == GLFW_KEY_F5) {
      g_edgeThreshold -= 0.001;
      std::cout << "g_edgeThreshold = " << g_edgeThreshold << std::endl;
    }

    if (key == GLFW_KEY_F6) {
      g_edgeThreshold += 0.001;
      std::cout << "g_edgeThreshold = " << g_edgeThreshold << std::endl;
    }

    if (key == GLFW_KEY_V && action == GLFW_PRESS) {
      g_edgeRemoval = !g_edgeRemoval;
      std::cout << "Edge removal " << (g_edgeRemoval ? "active" : "inactive") << std::endl;
    }

    // glfwSetMouseButtonCallback(window, [](GLFWwindow *window, int button, int action, int mods) {
    //   if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
    //     glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    //   }
    // });

    if (key == GLFW_KEY_LEFT && action == GLFW_PRESS) {
      if (densityFactor > 1) {
        densityFactor -= 1;
        std::cout << "densityFactor: " << densityFactor << std::endl;
        switchDensity = true;
      }
    }

    if (key == GLFW_KEY_RIGHT && action == GLFW_PRESS) {
      densityFactor += 1;
      std::cout << "densityFactor: " << densityFactor << std::endl;
      switchDensity = true;
    }

    if (key == GLFW_KEY_P && action == GLFW_PRESS) {
      g_glPoints = !g_glPoints;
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

  // glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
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
      pcl = std::make_unique<HashSplatting>(plyPath, WIDTH, HEIGHT);
      currMethod = 2;
    } else {
      pcl = std::make_unique<PointCloud>(std::vector<Point>(), WIDTH, HEIGHT);
    }

    std::unique_ptr<IRenderable> mesh;
    Camera camera;

    if (experimentName.Get() == "sphere") {
      mesh = std::make_unique<Sphere>(200, 200);
      camera = Camera(glm::vec3(0.0, 0.0, -2.0));
    } else {
      mesh = std::make_unique<Mesh>("./models/" + experimentName.Get() + ".obj");
      //camera = Camera(glm::vec3(3.14402, 1.24046, -2.54226), glm::vec3(-0.273527, 0.939555, 0.20596), 143.021, -20.0231);
      camera = Camera(glm::vec3(2.08907, 1.08538, -3.1437), glm::vec3(-0.0168623, 0.983696, 0.179047), 95.3802, -10.3604);
      //camera = Camera(glm::vec3(1.85796, 1.02564, -0.542437));
    }

    glfwSetWindowUserPointer(window, &camera);

    std::default_random_engine generator;
    generator.seed(1);
    std::normal_distribution<float> distribution_L(0.0f, 0.01f);
    std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);

    std::vector<Point> P;
    if (experimentName.Get() == "dragon") {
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

            P.push_back(p);
          }
        }
      }
    }

    pcl = std::make_unique<PointCloud>(P, WIDTH, HEIGHT); // init empty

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

    glm::mat3 intrinsics = glm::mat3(363.58, 0.0f, 250.32f, 0.0f, 363.53f, 212.55f, 0.0f, 0.0f, 1.0f);

    // 1.4328 1.3694 -0.3254 0.7608 0.1128 -0.6342 0.0799
    auto translation = glm::translate(glm::vec3(1.4328f, 1.3694f, -0.3254f));
    auto rotation = glm::toMat4(glm::quat(0.0799f, 0.7608f, 0.1128f, -0.6342f));

    auto cam = translation * rotation;

    int numSnapShots = 0;
    Camera snapShotPos = Camera(camera);
    std::vector<std::shared_ptr<Frustum>> frustums;

    double lastFrame = 0.0f;

    std::ifstream snapshotFile("snapshots_density.txt");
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



    auto replayPoints = [&](float noiseMultiplicator, int maxSnapshots) {
      auto pointsAtFrame = std::vector<std::vector<Point>>();
      for (int i = 0; i < snapshotPoses.size(); i++) {
        auto snapshotPose = snapshotPoses[i];
        auto snapshot = sim.getPointsFromDirection(mesh, snapshotPose, noiseMultiplicator);
        pointsAtFrame.push_back(snapshot);
      }
      return pointsAtFrame;
    };

    auto mergeFirstX = [&](const std::vector<std::vector<Point>>& pointsAtFrame, int maxSnapshots) {
      size_t size = 0;
      for(int i = 0; i < std::min(size_t(maxSnapshots), pointsAtFrame.size()); i++){
        size += pointsAtFrame[i].size();
      }
      auto points = std::vector<Point>(size);
      for (int i = 0; i < std::min(size_t(maxSnapshots), pointsAtFrame.size()); i++) {
        points.insert(points.end(), pointsAtFrame[i].begin(),
                      pointsAtFrame[i].end());
      }
      return points;
    };

    int maxSnapshots = 1;
    auto pointsAtFrame = replayPoints(1.0, maxSnapshots);
    pcl = std::make_unique<PointCloud>(mergeFirstX(pointsAtFrame, 1), WIDTH, HEIGHT);
    //  copy points into backup

    glPointSize(2);

    std::cout << "Rendering " << pcl->getPoints().size() << " points" << std::endl;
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

      static bool firstsnapShot = true;
      if (takeSnapShot) {
        // auto snapshot = sim.getPointsFromDirection(mesh, view, SimulatorNoiseInfo{true, 0.002, 0.0001});

        std::ofstream snapshotFile;
        if (firstsnapShot) {
          snapshotFile.open("snapshots.txt", std::ofstream::out | std::ofstream::trunc);
          snapshotFile.close();
          firstsnapShot = false;
        }

        snapshotFile.open("snapshots.txt", std::ofstream::app);
        for (int i = 0; i < 4; i++) {
          for (int j = 0; j < 4; j++) {
            snapshotFile << view[i][j];
            if (j < 3)
              snapshotFile << " ";
          }
          snapshotFile << std::endl;
        }
        snapshotFile.close();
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
          pcl = std::make_unique<HashSplatting>(snapshot, WIDTH, HEIGHT);
          break;
        default:
          break;
        }
        if (numSnapShots == 0) {
          snapShotPos = Camera(camera);
        }
        glfwPollEvents();

        auto frustum = std::make_shared<Frustum>(projection, view);
        frustums.push_back(frustum);
        numSnapShots++;
        takeSnapShot = false;

        std::cout << "Rendering " << pcl->getPoints().size() << " points" << std::endl;
      }

      if(switchDensity){
        auto points = mergeFirstX(pointsAtFrame, densityFactor);
        switch (currMethod) {
        case 0:
          pcl = std::make_unique<PointCloud>(points, WIDTH, HEIGHT);
          break;
        case 1:
          pcl = std::make_unique<PointCloudEWA>(points, WIDTH, HEIGHT);
          break;
        case 2:
          pcl = std::make_unique<HashSplatting>(points, WIDTH, HEIGHT);
          break;
        default:
          break;
        }
        switchDensity = false;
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

        frustums.clear();
        resetNextFrame = false;
        firstsnapShot = false;
      }

      if (resetCameraToSnapShot) {
        camera = Camera(snapShotPos);

        resetCameraToSnapShot = false;
      }

      // std::cout << camera.Position.x << " " << camera.Position.y << " " << camera.Position.z << " ";
      // std::cout << camera.Up.x << " " << camera.Up.y << " " << camera.Up.z << " ";
      // std::cout << camera.Yaw << " " << camera.Pitch << std::endl;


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
          pcl = std::make_unique<HashSplatting>(points, WIDTH, HEIGHT);
          std::cout << "Using method: EWA Anisotropic" << std::endl;
          break;
        default:
          break;
        }
        switchMethod = false;
      }
      glfwPollEvents();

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
      } else {
        if (!hideMesh) {
          mesh->render(view, projection);
        } else {
          pcl->render(view, projection);
        }
      }

      // for (const auto &frustum : frustums) {
      //   frustum->render(view, projection);
      // }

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
          methodName = "hash";
          break;
        }
        std::string outputFileName =
            outputDir + "/" + methodName + "/" + "density_" + std::to_string(densityFactor) + ".png";

        lodepng::encode(outputFileName, flipBuffer, WIDTH, HEIGHT, LCT_RGB, 8U);

        outputFileName = outputDir + "/" + methodName + "/" + "depth_" + std::to_string(densityFactor) + ".png";

        auto mse = frameBufferDiffRenderer.computeMSE();
        auto mae = frameBufferDiffRenderer.computeMAE();
        auto rmse = frameBufferDiffRenderer.computeRMSE();

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        pcl->render(view, projection);
        pcl->saveDepthToImage(outputFileName);

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        mesh->render(view, projection);
        mesh->saveDepthToImage(outputDir + "/mesh_depth.png");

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
  if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
    camera.ProcessKeyboard(TURN_LEFT, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
    camera.ProcessKeyboard(TURN_RIGHT, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS)
    camera.ProcessKeyboard(TILT_UP, deltaTime);
  if (glfwGetKey(window, GLFW_KEY_F) == GLFW_PRESS)
    camera.ProcessKeyboard(TILT_DOWN, deltaTime);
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