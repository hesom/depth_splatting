#include "pointcloudewa.h"

#include <glm/gtc/type_ptr.hpp>

#include "splat.vert.h"
#include "splatcount.frag.h"
#include "splat.frag.h"
#include "visibility.vert.h"
#include "fullscreenquad.vert.h"
#include "final.frag.h"
#include "utils.h"
#include <iostream>

namespace splatting
{
    PointCloudEwa::PointCloudEwa(int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight)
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
    PointCloudEwa::PointCloudEwa(const std::vector<Point> &points, int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight)
    {
        m_points = points;

        initBuffers();
        initShaderProgram();
    }
    PointCloudEwa::PointCloudEwa(const std::string &filePath, int fbWidth, int fbHeight) : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight)
    {
        m_points = readPLY(filePath);
        initBuffers();
        initShaderProgram();
    }
    PointCloudEwa::~PointCloudEwa()
    {
        glDeleteTextures(1, &m_depthAccTexture);
        glDeleteTextures(1, &m_colorAccTexture);
        glDeleteTextures(1, &m_counterTexture);

        glDeleteRenderbuffers(1, &m_depthBuffer);
        glDeleteFramebuffers(1, &m_fbo);
        
        glDeleteBuffers(1, &m_quadVbo);
        glDeleteVertexArrays(1, &m_quadVao);

        glDeleteProgram(m_visibilityPassProgram);
        glDeleteProgram(m_finalPassProgram);
    }

    void PointCloudEwa::initBuffers()
    {
        PointCloud::initBuffers();

        glGenTextures(1, &m_depthAccTexture);
        glBindTexture(GL_TEXTURE_2D, m_depthAccTexture);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);

        glGenTextures(1, &m_colorAccTexture);
        glBindTexture(GL_TEXTURE_2D, m_colorAccTexture);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);

        glGenTextures(1, &m_counterTexture);
        glBindTexture(GL_TEXTURE_2D, m_counterTexture);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);

        glBindTexture(GL_TEXTURE_2D, 0);

        glGenRenderbuffers(1, &m_depthBuffer);
        glBindRenderbuffer(GL_RENDERBUFFER, m_depthBuffer);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, m_frameBufferWidth, m_frameBufferHeight);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);

        glGenFramebuffers(1, &m_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_colorAccTexture, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, m_counterTexture, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, m_depthAccTexture, 0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, m_depthBuffer);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

        glGenVertexArrays(1, &m_quadVao);
        glBindVertexArray(m_quadVao);
        glGenBuffers(1, &m_quadVbo);
        glBindBuffer(GL_ARRAY_BUFFER, m_quadVbo);
        float quadVertices[] = {  
            // positions   // texCoords
            -1.0f,  1.0f,  0.0f, 1.0f,
            -1.0f, -1.0f,  0.0f, 0.0f,
            1.0f, -1.0f,  1.0f, 0.0f,

            -1.0f,  1.0f,  0.0f, 1.0f,
            1.0f, -1.0f,  1.0f, 0.0f,
            1.0f,  1.0f,  1.0f, 1.0f
        };	
        glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), &quadVertices, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    }

    void PointCloudEwa::initShaderProgram()
    {
        PointCloud::initShaderProgram();

        auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
        auto vertexSourceStr = std::string(VISIBILITY_VERT_STR);
        const char *vertexSource = vertexSourceStr.c_str();
        glShaderSource(vertexShader, 1, &vertexSource, nullptr);
        glCompileShader(vertexShader);
        if (!checkShader(vertexShader, GL_VERTEX_SHADER))
        {
            throw std::runtime_error("Vertex shader compilation failed");
        }

        auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
        auto fragmentSourceStr = std::string(SPLAT_FRAG_STR);
        const char *fragmentSource = fragmentSourceStr.c_str();
        glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
        glCompileShader(fragmentShader);
        if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER))
        {
            throw std::runtime_error("Fragment shader compilation failed");
        }

        m_visibilityPassProgram = glCreateProgram();
        glAttachShader(m_visibilityPassProgram, vertexShader);
        glAttachShader(m_visibilityPassProgram, fragmentShader);

        glLinkProgram(m_visibilityPassProgram);

        if (!checkProgram(m_visibilityPassProgram))
        {
            throw std::runtime_error("Shader program linking failed");
        }

        glDetachShader(m_visibilityPassProgram, vertexShader);
        glDetachShader(m_visibilityPassProgram, fragmentShader);
        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);

        vertexShader = glCreateShader(GL_VERTEX_SHADER);
        vertexSourceStr = std::string(FULLSCREENQUAD_VERT_STR);
        vertexSource = vertexSourceStr.c_str();
        glShaderSource(vertexShader, 1, &vertexSource, nullptr);
        glCompileShader(vertexShader);
        if (!checkShader(vertexShader, GL_VERTEX_SHADER))
        {
            throw std::runtime_error("Vertex shader compilation failed");
        }

        fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
        fragmentSourceStr = std::string(FINAL_FRAG_STR);
        fragmentSource = fragmentSourceStr.c_str();
        glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
        glCompileShader(fragmentShader);
        if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER))
        {
            throw std::runtime_error("Fragment shader compilation failed");
        }

        m_finalPassProgram = glCreateProgram();
        glAttachShader(m_finalPassProgram, vertexShader);
        glAttachShader(m_finalPassProgram, fragmentShader);

        glLinkProgram(m_finalPassProgram);

        if (!checkProgram(m_finalPassProgram))
        {
            throw std::runtime_error("Shader program linking failed");
        }

        glDetachShader(m_finalPassProgram, vertexShader);
        glDetachShader(m_finalPassProgram, fragmentShader);
        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);
    }

    std::string PointCloudEwa::getVertexShaderSource() const
    {
        return SPLAT_VERT_STR;
    }

    std::string PointCloudEwa::getFragmentShaderSource() const
    {
        return SPLATCOUNT_FRAG_STR;
    }

    void PointCloudEwa::setUniformVariables(const glm::mat4& modelview, const glm::mat4& projection) const
    {
        PointCloud::setUniformVariables(modelview, projection);

        glUseProgram(m_visibilityPassProgram);
        auto modelviewLoc = glGetUniformLocation(m_program, "modelview");
        glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
        auto projectionLoc = glGetUniformLocation(m_program, "projection");
        glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));

        glUseProgram(m_finalPassProgram);
        auto colorLoc = glGetUniformLocation(m_finalPassProgram, "colorAccTexture");
        glUniform1i(colorLoc, 0);
        auto depthLoc = glGetUniformLocation(m_finalPassProgram, "depthAccTexture");
        glUniform1i(depthLoc, 1);
        auto counterLoc = glGetUniformLocation(m_finalPassProgram, "counterTexture");
        glUniform1i(counterLoc, 2);
    }

    void PointCloudEwa::render(const glm::mat4& modelview, const glm::mat4& projection) const
    {
        glEnable(GL_CULL_FACE);
        glCullFace(GL_FRONT);
        glEnable(GL_DEPTH_TEST);

        setUniformVariables(modelview, projection);
        glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(m_visibilityPassProgram);
        glDrawBuffer(GL_COLOR_ATTACHMENT0);

        glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        glBindVertexArray(m_vao);
        glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());

        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_FALSE);
        glEnable(GL_BLEND);
        glBlendEquationSeparate(GL_FUNC_ADD, GL_MIN);
        glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ONE, GL_ONE);
        GLenum drawBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2};
        glDrawBuffers(3, drawBuffers);
        glUseProgram(m_program);
        glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_CULL_FACE);
        glDisable(GL_DEPTH_TEST);

        glUseProgram(m_finalPassProgram);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_colorAccTexture);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, m_depthAccTexture);
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, m_counterTexture);

        glBindVertexArray(m_quadVao);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        glDisable(GL_CULL_FACE);
        glDisable(GL_DEPTH_TEST);
    }
} // namespace splatting