#include <gtest/gtest.h>
#include <GLFW/glfw3.h>
#include <glad/glad.h>

#include <iostream>
#include "pointcloud.h"

using namespace splatting;

int main(int argc, char **argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

/**
 * Sets up a window and gl context
 */
class GLTest : public ::testing::Test
{
protected:
    GLFWwindow *window;
    void SetUp() override
    {
        if (!glfwInit())
        {
            throw std::runtime_error("Failed to initialize GLFW");
        }

        glfwSetErrorCallback([](int error, const char *description) {
            fprintf(stderr, "Error: %s\n", description);
        });
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        window = glfwCreateWindow(640, 480, "Test", nullptr, nullptr);
        if (!window)
        {
            glfwTerminate();
            throw std::runtime_error("Failed to create window");
        }

        glfwMakeContextCurrent(window);
        if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress))
        {
            throw std::runtime_error("Failed to create OpenGL context");
        }

        glViewport(0, 0, 640, 480);
    }

    void TearDown() override
    {
        glfwDestroyWindow(window);
        glfwTerminate();
    }
};

TEST_F(GLTest, PointCloudSetup)
{
    EXPECT_NO_THROW(PointCloud p);
}

TEST_F(GLTest, CorrectNumOfPoints)
{
    Point p;
    p.position = { 0.0f, 0.0f, 0.0f };
    p.normal = { 0.0f, 0.0f, 0.0f };
    p.color = { 255, 0, 0};
    p.confidence = 0.0f;
    p.radius = 0.0f;

    PointCloud pcl({p});

    EXPECT_EQ(pcl.getPoints().size(), 1);
}

TEST_F(GLTest, NoRenderError)
{
    PointCloud pcl;
    pcl.render(glm::mat4(1), glm::mat4(1));
    auto err = glGetError();
    EXPECT_EQ(err, GL_NO_ERROR);
}

TEST_F(GLTest, PCLoadFromFile)
{
    PointCloud pcl("../models/scene0_anim2.ply");
    EXPECT_GT(pcl.getPoints().size(), 1);
    EXPECT_ANY_THROW(PointCloud pcl2("notexisting"));
}