#include "pointcloudacc.h"

#include "acc.vert.h"
#include "acc.frag.h"
#include <iostream>

namespace splatting
{
    PointCloudAcc::PointCloudAcc(int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight)
    {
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
    PointCloudAcc::PointCloudAcc(const std::vector<Point> &points, int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight)
    {
        m_points = points;

        initBuffers();
        initShaderProgram();
    }
    PointCloudAcc::PointCloudAcc(const std::string &filePath, int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight)
    {
        m_points = readPLY(filePath);
        initBuffers();
        initShaderProgram();
    }
    PointCloudAcc::~PointCloudAcc()
    {
        glDeleteTextures(1, &m_depthAccTexture);
        glDeleteTextures(1, &m_colorAccTexture);
        glDeleteTextures(1, &m_accCountTexture);
    }

    void PointCloudAcc::initBuffers()
    {
        PointCloud::initBuffers();

        glGenTextures(1, &m_depthAccTexture);
        glBindTexture(GL_TEXTURE_2D, m_depthAccTexture);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, m_frameBufferWidth, m_frameBufferHeight);

        glGenTextures(1, &m_colorAccTexture);
        glBindTexture(GL_TEXTURE_2D, m_colorAccTexture);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);

        glGenTextures(1, &m_accCountTexture);
        glBindTexture(GL_TEXTURE_2D, m_accCountTexture);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, m_frameBufferWidth, m_frameBufferHeight);

        glBindTexture(GL_TEXTURE_2D, 0);
    }

    std::string PointCloudAcc::getVertexShaderSource() const
    {
        return ACC_VERT_STR;
    }

    std::string PointCloudAcc::getFragmentShaderSource() const
    {
        return ACC_FRAG_STR;
    }

    void PointCloudAcc::render(const glm::mat4 &modelview, const glm::mat4 &projection) const
    {
        glEnable(GL_CULL_FACE);
        glCullFace(GL_FRONT);
        glDisable(GL_DEPTH_TEST); // this is important

        glUseProgram(m_program);
        setUniformVariables(modelview, projection);

        float zero[] = {0.0f, 0.0f, 0.0f, 0.0f};

        glClearTexImage(m_depthAccTexture, 0, GL_RED, GL_FLOAT, zero);
        glClearTexImage(m_colorAccTexture, 0, GL_RGBA, GL_FLOAT, zero);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glBindImageTexture(0, m_depthAccTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32F);
        glBindImageTexture(1, m_colorAccTexture, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32F);
        glBindVertexArray(m_vao);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, this->size());

        glDisable(GL_CULL_FACE);
    }
} // namespace splatting