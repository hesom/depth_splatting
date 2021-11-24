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

// constants

float DOWNSAMPLE_FACTOR = 1.0f;
int WIDTH = 1920 * DOWNSAMPLE_FACTOR;
int HEIGHT = 1080 * DOWNSAMPLE_FACTOR;
float FX = 1051.814573381346f * DOWNSAMPLE_FACTOR;
float FY = 1051.840382433854 * DOWNSAMPLE_FACTOR;
float CX = 936.9108745922894 * DOWNSAMPLE_FACTOR;
float CY = 567.0225287802173 * DOWNSAMPLE_FACTOR;
// float FX = 960 * DOWNSAMPLE_FACTOR;
// float FY = 960 * DOWNSAMPLE_FACTOR;
// float CX = 959.5 * DOWNSAMPLE_FACTOR;
// float CY = 539.5 * DOWNSAMPLE_FACTOR;
float NEAR = 0.01f;
float FAR = 8.0f;

const std::string WINDOW_TITLE = "Depth Splatting";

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

  std::cout << fs::current_path() << std::endl;

  args::ArgumentParser parser("Splatting research program");
  args::Group method(parser, "Specify the rendering method", args::Group::Validators::AtMostOne);
  args::Command basic(method, "basic", "Basic splatting");
  args::Command ewa(method, "ewa", "EWA-like splatting");
  args::Command mls(method, "mls", "novel anisotropic moving least squares method");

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
        g_histThreshold -= 1;
      std::cout << "g_histThreshold: " << g_histThreshold << std::endl;
    }

    if (key == GLFW_KEY_F4 && action == GLFW_PRESS) {
      g_histThreshold += 1;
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
  //glfwSwapInterval(0);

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
    std::unique_ptr<PointCloud> pcl;

    Camera camera;

    glfwSetWindowUserPointer(window, &camera);

    glm::mat4 T;
    Simulator sim;
    
    // clang-format off
    glm::mat3 intrinsics = glm::mat3(FX,    0.0f,   CX,
                                     0.0f,  FY,     CY,
                                     0.0f,  0.0f,   1.0f);

    //clang-format on

    // clang-format off
    auto extrinsics1 = glm::mat4(
      0.99997013807296753, -0.0060835699550807476, 0.0047704866155982018, 0,
      0.0060899294912815094, 0.99998056888580322, -0.0013198106316849589, -0,
      -0.0047623645514249802, 0.0013488231925293803, 0.99998772144317627, -0,
      -0.003079060697928071, -0.005408196710050106, -0.0063748895190656185, 1
    );

    auto extrinsics8 = glm::mat4(
        0.99926644563674927, -0.013576909899711609, 0.035807572305202484, 0,
        0.013212417252361774, 0.99985861778259277, 0.010396305471658707, -0,
        -0.035943657159805298, -0.0099155735224485397, 0.99930453300476074, -0,
        -0.040916983038187027, 0.00057525408919900656, -0.040956743061542511, 1
    );

    auto extrinsics25 = glm::mat4(
      0.99767583608627319, -0.020536620169878006, 0.064971275627613068, 0,
      0.021412629634141922, 0.99968856573104858, -0.012815422378480434, -0,
      -0.064687855541706085, 0.014176840893924236, 0.99780476093292236, -0,
      -0.036642085760831833, 0.0015365714207291603, -0.18156352639198303, 1 
    );

    auto extrinsics99 = glm::mat4(
      0.99142539501190186, -0.062741748988628387, 0.11462545394897461, 0,
      0.069798201322555542, 0.99583745002746582, -0.058618124574422836, -0,
      -0.11047050356864929, 0.066116154193878174, 0.99167782068252563, -0,
      0.028027117252349854, 0.0061038956046104431, -0.71337175369262695, 1 
    );

    auto extrinsics577 = glm::mat4(
        0.96409904956817627, -0.037159215658903122, 0.26292738318443298, 0.0,
        0.079379677772521973, 0.98521465063095093, -0.1518293023109436, 0.0,
        -0.25339776277542114, 0.16724954545497894, 0.95279443264007568, 0.0,
        -0.1284029483795166, -0.077371105551719666, -1.4951531887054443, 1.0
    );

    auto extrinsics577_new = glm::mat4(
        0.96409904956817627, -0.037159215658903122, -0.26292738318443298, 0.0,
        0.079379677772521973, 0.98521465063095093, 0.1518293023109436, 0.0,
        0.25339776277542114, -0.16724954545497894, 0.95279443264007568, 0.0,
        -0.1284029483795166, -0.077371105551719666, 1.4951531887054443, 1.0
    );

    auto extrinsics_synth_100 = glm::mat4(
      0.984808013146978, 1.15750244514268e-07, -0.17364840048521, 0,
      -1.18679999999999e-09, 1, -1.11022302462516e-16, 0,
      0.17364792543992, 1.66509722621111e-07, 0.984807711596835, 0,
      0.0333330252372035, 2.20986951271485e-06, -0.333337827604489, 1
    );

    auto extrinsics_synth_299 = glm::mat4(
      0.891402034312904,4.99885919241772e-07,-0.453212865827405,0,
      1.01248999999999e-08,1, 7.21644966006352e-16,0,
      0.453212932511633,-3.11285789200699e-07,0.891402539162552, 0, 
      0.178333062941767, 0.0196674918347646,-0.819995079232403, 1
    );

    auto extrinsics_bundle_last = glm::transpose(glm::mat4(
      0.998446, 0.0438062, -0.0344951, -0.166205,
      -0.0421747, 0.998023, 0.0466509, 0.0778696,
      0.0364706, -0.0451235, 0.998318, 0.594895,
      0, 0, 0, 1 
    ));

    // Transform of GT camera poses
    const auto coordinateTransform =
        glm::mat4(
            {-1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 1.0f, 0.0f, 0.0f,
             0.0f, 0.0f, -1.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 1.0f});

    const auto coordinateTransform_bundle =
        glm::mat4(
            {-1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, -1.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 1.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 1.0f});
    // clang-format on


    extrinsics1 = coordinateTransform * glm::inverse(extrinsics1) * coordinateTransform;
    extrinsics8 = coordinateTransform * glm::inverse(extrinsics8) * coordinateTransform;
    extrinsics25 = coordinateTransform * glm::inverse(extrinsics25) * coordinateTransform;
    extrinsics99 = coordinateTransform * glm::inverse(extrinsics99) * coordinateTransform;
    extrinsics577 = coordinateTransform * glm::inverse(extrinsics577) * coordinateTransform;
    extrinsics_synth_100 = coordinateTransform * glm::inverse(extrinsics_synth_100) * coordinateTransform;
    extrinsics_synth_299 = coordinateTransform * glm::inverse(extrinsics_synth_299) * coordinateTransform;
    extrinsics_bundle_last = coordinateTransform_bundle * glm::inverse(extrinsics_bundle_last) * coordinateTransform_bundle;

    // ref always has identity extrinsics matrix
    auto I = glm::mat4(1.0f);

    // auto points = sim.getPointsFromDepthFile("./models/test_ref.png", I, intrinsics, 1000.0f, glm::vec3(1.0f, 0.0f, 0.0f));
    // auto points= sim.getPointsFromDepthFile("./models/synth_ref.png", I, intrinsics, 1000.0f, glm::vec3(1.0f, 0.0f, 0.0f));
    auto points= sim.getPointsFromDepthFile("./models/bundle_book/bundle_ref.png", I, intrinsics, 1000.0f, glm::vec3(1.0f, 0.0f, 0.0f));
    // auto points1 = sim.getPointsFromDepthFile("./models/test_1.png", I, extrinsics1, 1000.0f);
    // auto points8 = sim.getPointsFromDepthFile("./models/test_8.png", extrinsics8, intrinsics, 1000.0f);
    // auto points25 = sim.getPointsFromDepthFile("./models/test_25.png", extrinsics25, intrinsics, 1000.0f);
    // auto points99 = sim.getPointsFromDepthFile("./models/test_99.png", extrinsics99, intrinsics, 1000.0f);
    // auto points577 = sim.getPointsFromDepthFile("./models/test_577.png", extrinsics577, intrinsics, 1000.0f, glm::vec3(0.0f, 1.0f, 0.0f));
    // auto points_synth_100 = sim.getPointsFromDepthFile("./models/synth_100.png", extrinsics_synth_100, intrinsics, 1000.0f, glm::vec3(0.0f, 0.0f, 1.0f));
    // auto points_synth_299 = sim.getPointsFromDepthFile("./models/synth_299.png", extrinsics_synth_299, intrinsics, 1000.0f, glm::vec3(0.0f, 1.0f, 0.0f));
    auto points_bundle_last = sim.getPointsFromDepthFile("./models/bundle_book/bundle_last.png", extrinsics_bundle_last, intrinsics, 1000.0f, glm::vec3(0.0f, 0.0f, 1.0f));


    // points.insert(points.end(), std::make_move_iterator(points1.begin()), std::make_move_iterator(points1.end()));
    // points.insert(points.end(), std::make_move_iterator(points8.begin()), std::make_move_iterator(points8.end()));
    // points.insert(points.end(), std::make_move_iterator(points25.begin()), std::make_move_iterator(points25.end()));
    // points.insert(points.end(), std::make_move_iterator(points99.begin()), std::make_move_iterator(points99.end()));
    // points.insert(points.end(), std::make_move_iterator(points_synth_100.begin()), std::make_move_iterator(points_synth_100.end()));
    // points.insert(points.end(), std::make_move_iterator(points_synth_299.begin()), std::make_move_iterator(points_synth_299.end()));
    points.insert(points.end(), std::make_move_iterator(points_bundle_last.begin()), std::make_move_iterator(points_bundle_last.end()));

    pcl = std::make_unique<PointCloud>(points, WIDTH, HEIGHT); // init empty

    int currMethod = 0;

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
          pcl = std::make_unique<HistogramSplatting>(points, WIDTH, HEIGHT);
          std::cout << "Using method: EWA Anisotropic" << std::endl;
          break;
        default:
          break;
        }
        switchMethod = false;
      }

      glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);

      pcl->render(view, projection);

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