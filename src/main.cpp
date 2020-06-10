// defines
#define _USE_MATH_DEFINES

// system headers
#include <iostream>
#include <memory>

// dependency headers
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtx/transform.hpp>
#include <tinyply.h>

// internal headers
#include "pointcloud.h"
#include "pointcloudacc.h"
#include "camera.h"

// constants

// camera parameters
const int WIDTH = 1600;
const int HEIGHT = 900;
const float FX = 528.0f;
const float FY = 528.0f;
const float CX = 320.0f;
const float CY = 240.0f;

// clipping planes in m
const float NEAR = 0.01f;
const float FAR = 30.0f;

void processInput(GLFWwindow *window, Camera &camera, double deltaTime);

int main()
{
    using namespace splatting;
    GLFWwindow *window;
    glfwSetErrorCallback([](int error, const char *description) {
        fprintf(stderr, "Error: %s\n", description);
    });
    if (!glfwInit())
    {
        throw std::runtime_error("Failed to initialize GLFW");
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    window = glfwCreateWindow(WIDTH, HEIGHT, "Depth Splatting", nullptr, nullptr);
    if (!window)
    {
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
        if (firstMouse)
        {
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

    glfwSetFramebufferSizeCallback(window, [](GLFWwindow *window, int width, int height) {
        glViewport(0, 0, width, height);
    });

    glfwMakeContextCurrent(window);
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
    {
        throw std::runtime_error("Failed to create OpenGL context");
    }

    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    glViewport(0, 0, WIDTH, HEIGHT);
    glEnable(GL_DEPTH_TEST);
    {
        double lastFrame = 0.0f;
        std::unique_ptr<PointCloud> pcl = std::make_unique<PointCloudAcc>("./models/scene0_anim2.ply", WIDTH, HEIGHT);
        //std::unique_ptr<PointCloud> pcl = std::make_unique<PointCloud>("./models/scene0_anim2.ply");
        while (!glfwWindowShouldClose(window))
        {
            int width, height;
            glfwGetFramebufferSize(window, &width, &height);
            auto projection = glm::perspective(glm::radians(60.0f), (float)width / (float)height, NEAR, FAR);
            auto view = camera.GetViewMatrix();
            double currentFrame = glfwGetTime();
            double deltaTime = glfwGetTime() - lastFrame;
            lastFrame = currentFrame;
            processInput(window, camera, deltaTime);
            glClear(GL_DEPTH_BUFFER_BIT | GL_COLOR_BUFFER_BIT);
            pcl->render(projection * view);
            glfwSwapBuffers(window);
            glfwPollEvents();
        }
    }

    glfwTerminate();

    return 0;
}

void processInput(GLFWwindow *window, Camera &camera, double deltaTime)
{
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