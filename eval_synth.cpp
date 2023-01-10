// defines
#define _USE_MATH_DEFINES

// system headers
#define _SILENCE_EXPERIMENTAL_FILESYSTEM_DEPRECATION_WARNING
#include <experimental/filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <regex>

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
#include "histogram_splatting.h"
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
#include "frustum.h"

// constants

float DOWNSAMPLE_FACTOR = 1.0f;


float FX_INP = 256.0;
float FY_INP = 256.0;
float CX_INP = 256.5;
float CY_INP = 212.5;

int WIDTH = 512*DOWNSAMPLE_FACTOR;
int HEIGHT = 424*DOWNSAMPLE_FACTOR;
float FX = FX_INP*DOWNSAMPLE_FACTOR;
float FY = FY_INP*DOWNSAMPLE_FACTOR;
float CX = CX_INP*DOWNSAMPLE_FACTOR;
float CY = CY_INP*DOWNSAMPLE_FACTOR;
// float FX = 960 * DOWNSAMPLE_FACTOR;
// float FY = 960 * DOWNSAMPLE_FACTOR;
// float CX = 959.5 * DOWNSAMPLE_FACTOR;
// float CY = 539.5 * DOWNSAMPLE_FACTOR;
float NEAR = 0.01f;
float FAR = 8.0f;

const std::string WINDOW_TITLE = "Depth Splatting";
const std::string BASE_DIR = std::string(DATA_DIR) + std::string("/SyntheticV2");
const std::string EXPERIMENT_NAME = "synth2";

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

void processInput(GLFWwindow *window, Camera &camera, double deltaTime);
void APIENTRY glDebugOutput(GLenum source, GLenum type, unsigned int id, GLenum severity, GLsizei length,
                            const char *message, const void *userParam);

int main(int argc, char **argv) {

  using namespace splatting;
  namespace fs = std::experimental::filesystem;

  g_histDz = 0.01f;
  g_histThreshold = 1.0f;
  g_drawFarthest = true;

  std::cout << fs::current_path() << std::endl;

  args::ArgumentParser parser("Splatting research program");
  args::Group method(parser, "Specify the rendering method", args::Group::Validators::AtMostOne);
  args::Command basic(method, "basic", "Basic splatting");
  args::Command ewa(method, "ewa", "EWA-like splatting");
  args::Command mls(method, "mls", "novel anisotropic moving least squares method");

  std::string outputDir = "./results/" + EXPERIMENT_NAME;
  fs::create_directories(outputDir);
  fs::create_directories(outputDir + "/" + basic.Name());
  fs::create_directories(outputDir + "/" + ewa.Name());
  fs::create_directories(outputDir + "/" + mls.Name() + "_isotropic");
  fs::create_directories(outputDir + "/" + mls.Name() + "_anisotropic");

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

#ifndef NDEBUG
  glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, true);
#endif

  window = glfwCreateWindow(WIDTH, HEIGHT, WINDOW_TITLE.c_str(), nullptr, nullptr);
  if (!window) {
    glfwTerminate();
    throw std::runtime_error("Failed to create window");
  }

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
      std::cout << "Use overlapping bins: " << g_overlappingBins << std::endl;
    }

    if (key == GLFW_KEY_Y && action == GLFW_PRESS) {
      takeSnapShot = true;
    }

    if (key == GLFW_KEY_H && action == GLFW_PRESS) {
      hideMesh = !hideMesh;
    }

    if (key == GLFW_KEY_J && action == GLFW_PRESS) {
      g_useZmin = !g_useZmin;
      std::cout << "Use z_Min: " << g_useZmin << std::endl;
    }

    if (key == GLFW_KEY_T && action == GLFW_PRESS) {
      resetCameraToSnapShot = true;
    }

    if (key == GLFW_KEY_F11 && action == GLFW_PRESS) {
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

  // glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
  glfwPollEvents();
  glViewport(0, 0, WIDTH, HEIGHT);
  {
    std::unique_ptr<PointCloud> pcl;

    Camera camera(-0.479429, 0.88856, -2.42975, -0.0310572, 0.856898, -0.51455, -93.4541, -31.03);

    glfwSetWindowUserPointer(window, &camera);

    glm::mat4 T;
    Simulator sim;
    FrameBufferDifferenceRenderer frameBufferDiffRenderer(WIDTH, HEIGHT);

    std::vector<std::string> trajFiles;
    for(const auto& entry : fs::directory_iterator(BASE_DIR + "/trajectory")) {
      trajFiles.push_back(entry.path().string());
    }

    std::vector<std::string> rgbFiles;
    for (const auto &entry : fs::directory_iterator(BASE_DIR + "/color")) {
      rgbFiles.push_back(entry.path().string());
    }

    std::vector<std::string> depthFiles;
    for (const auto &entry : fs::directory_iterator(BASE_DIR + "/depth")) {
      depthFiles.push_back(entry.path().string());
    }

    std::vector<glm::mat4> cameraPoses;

    std::cout << rgbFiles.size() << " rgb files found" << std::endl;
    std::cout << depthFiles.size() << " depth files found" << std::endl;
    std::cout << trajFiles.size() << " camera poses found" << std::endl;

    std::sort(trajFiles.begin(), trajFiles.end());
    std::sort(rgbFiles.begin(), rgbFiles.end());
    std::sort(depthFiles.begin(), depthFiles.end());

    assert(rgbFiles.size() == depthFiles.size());

    // read trajectories
    for(const auto& trajFile : trajFiles){
      std::ifstream fh(trajFile);
      if(fh.fail()){
        std::cerr << "Could not open file: " << trajFile << std::endl;
        return -1;
      }

      glm::mat4 pose;
      std::string line;
      std::getline(fh, line);
      std::getline(fh, line);
      std::getline(fh, line);
      
      std::getline(fh, line);
      line = line.substr(1, line.size()-2);
      line = std::regex_replace(line, std::regex(","), " ");
      std::stringstream iss(line);
      for(int i = 0; i < 4; i++){
        iss >> pose[i][0];
      }

      std::getline(fh, line);
      line = line.substr(1, line.size()-2);
      line = std::regex_replace(line, std::regex(","), " ");
      iss.clear();
      iss.str(line);
      for(int i = 0; i < 4; i++){
        iss >> pose[i][1];
      }

      std::getline(fh, line);
      line = line.substr(1, line.size()-2);
      line = std::regex_replace(line, std::regex(","), " ");
      iss.clear();
      iss.str(line);
      for(int i = 0; i < 4; i++){
        iss >> pose[i][2];
      }

      std::getline(fh, line);
      line = line.substr(1, line.size()-2);
      line = std::regex_replace(line, std::regex(","), " ");
      iss.clear();
      iss.str(line);
      for(int i = 0; i < 4; i++){
        iss >> pose[i][3];
      }

      cameraPoses.push_back(pose);

      fh.close();
    }

    // read each line of /home/sommerhoff/projects/datasets/Scene3D/fountain/depth_vga.match into a pair of strings
    std::vector<std::pair<std::string, std::string>> matches;
    for (int i = 0; i < rgbFiles.size(); i++){
      matches.push_back(std::make_pair(rgbFiles.at(i), depthFiles.at(i)));
    }

    // clang-format off
    glm::mat3 intrinsics = glm::mat3(FX_INP,    0.0f,   CX_INP,
                                     0.0f,  FY_INP,     CY_INP,
                                     0.0f,  0.0f,   1.0f);

    //clang-format on

    // rauschlevel
    // Reale Bilder für RGB
    // Flying pixel
    // Video (Holoportation)

    auto points = std::vector<Point>();
    // std::vector<int> key_frame_indices = {1, 2, 3, 4, 5, 10, 25, 50};
    std::vector<int> key_frame_indices = {5, 10, 25, 50};
    // clang format off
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
    const auto coordinateTransform =
        glm::mat4(
            {-1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 1.0f, 0.0f, 0.0f,
             0.0f, 0.0f, -1.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 1.0f});

    const auto coordinateTransformMesh =
        glm::mat4(
            {1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, -1.0f, 0.0f, 0.0f,
             0.0f, 0.0f, -1.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 1.0f});
    // clang format on

    std::vector<std::shared_ptr<Frustum>> frustums;

    for(int idx : key_frame_indices){

      auto extrinsics = cameraPoses.at(idx);
      auto rgb_path = matches.at(idx).first;
      auto depth_path = matches.at(idx).second;

      extrinsics = coordinateTransform * glm::inverse(extrinsics) * coordinateTransform;

      auto points_frame = sim.getPointsAndColorFromFile(depth_path, rgb_path, extrinsics, intrinsics, 1000.0f, glm::vec3(1.0), 0.0f, 1.0f);
      points.insert(points.end(), std::make_move_iterator(points_frame.begin()),
                    std::make_move_iterator(points_frame.end()));

      auto frustum = std::make_shared<Frustum>(projection, extrinsics);
      frustums.push_back(frustum);
      glfwPollEvents();
    }

    pcl = std::make_unique<PointCloud>(points, WIDTH, HEIGHT); // init empty
    std::cout << "Rendering " << points.size() << " Points";

    auto mesh = std::make_unique<Mesh>(BASE_DIR + "/mesh.obj", coordinateTransform);

    int currMethod = 0;

    double lastFrame = 0.0f;
    while (!glfwWindowShouldClose(window)) {
      // const auto projection = glm::perspective(glm::radians(60.0f), (float)WIDTH / (float)HEIGHT, NEAR, FAR);
      
      const auto T =
        glm::mat4(
            {1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 1.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 1.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 1.0f});
      const auto flipCoords = glm::scale(glm::vec3(-1.0f, 1.0f, -1.0f));

      const auto view = T * glm::inverse(cameraPoses.at(7)) * T * flipCoords;
      double currentFrame = glfwGetTime();
      double deltaTime = glfwGetTime() - lastFrame;
      lastFrame = currentFrame;
      int fps = static_cast<int>(1.0f / deltaTime);
      std::string methodString = currMethod == 0 ? "Basic" : (currMethod == 1 ? "EWA" : "Anisotropic");
      std::string newTitle = WINDOW_TITLE + " | " + methodString + " | " + std::to_string(fps) + "fps";
      glfwSetWindowTitle(window, newTitle.c_str());
      processInput(window, camera, deltaTime);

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
      }
      else {
        if (!hideMesh) {
            mesh->render(view, projection);
        }else {
            pcl->render(view, projection);
        }
      }

      // for(const auto& frustum : frustums){
      //   frustum->render(view, projection);
      // }

      if(saveToFile){
        saveToFile = false;

        std::ofstream snapshotFile;

        snapshotFile.open("synth_camera.txt", std::ofstream::trunc);
        snapshotFile << camera.Position.x << " " << camera.Position.y << " " << camera.Position.z << std::endl;
        snapshotFile << camera.Up.x << " " << camera.Up.y << " " << camera.Up.z << std::endl;
        snapshotFile << camera.Yaw << " " << camera.Pitch << std::endl;
        snapshotFile.close();

        // create folder named "results" with subfolder called method name if doesn't exist and save depth image in it
        std::string methodString = currMethod == 0 ? "Basic" : (currMethod == 1 ? "EWA" : "Anisotropic");
        std::string folderName = "./results/" + EXPERIMENT_NAME + "/";
        if (!fs::exists(folderName)) {
          fs::create_directories(folderName);
        }
        std::string fileNameDepth = folderName + "/" + methodString + ".depth.png";
        std::string fileNameColor = folderName + "/" + methodString + ".color.png";
        std::string fileNameMesh = folderName + "/" + "mesh.depth.png";

        g_colorcodeCurvature = false;
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        pcl->render(view, projection);
        pcl->saveDepthToImage(fileNameDepth);
        g_colorcodeCurvature = true;
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        pcl->render(view, projection);
        pcl->saveColorToImage(fileNameColor);
        g_colorcodeCurvature = false;
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        mesh->render(view, projection);
        mesh->saveDepthToImage(fileNameMesh);
        g_colorcodeCurvature = true;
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