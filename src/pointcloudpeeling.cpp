#include "pointcloudpeeling.h"

#include <glm/gtc/type_ptr.hpp>

#include "peel.vert.h"
#include "peel.frag.h"
#include "fullscreenquad.vert.h"
#include "interpolate.frag.h"
#include "copy.frag.h"

#include "utils.h"
#include <iostream>

namespace splatting
{
    PointCloudPeeling::PointCloudPeeling(int fbWidth, int fbHeight, unsigned int numLayers)
        : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight), m_numLayers(numLayers)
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
    PointCloudPeeling::PointCloudPeeling(const std::vector<Point> &points, int fbWidth, int fbHeight, unsigned int numLayers)
        : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight), m_numLayers(numLayers)
    {
        m_points = points;

        initBuffers();
        initShaderProgram();
    }
    PointCloudPeeling::PointCloudPeeling(const std::string &filePath, int fbWidth, int fbHeight, unsigned int numLayers)
        : m_frameBufferWidth(fbWidth), m_frameBufferHeight(fbHeight), m_numLayers(numLayers)
    {
        m_points = readPLY(filePath);
        initBuffers();
        initShaderProgram();
    }

    void PointCloudPeeling::initBuffers()
    {
        PointCloud::initBuffers();

        GLint maxUnits;
        glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &maxUnits);
        if(maxUnits / 4 < m_numLayers)
        {
            throw std::runtime_error("Number of layers too large for available texture units");
        }

        glGenTextures(2, m_depthBufferTexture);
        for (int i = 0; i < 2; i++)
        {
            glBindTexture(GL_TEXTURE_2D, m_depthBufferTexture[i]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT24, m_frameBufferWidth, m_frameBufferHeight);
        }

        m_colorLayerTexture = new GLuint[m_numLayers];
        m_depthLayerTexture = new GLuint[m_numLayers];
        m_centerLayerTexture = new GLuint[m_numLayers];
        m_positionLayerTexture = new GLuint[m_numLayers];

        glGenTextures(m_numLayers, m_colorLayerTexture);
        for (int i = 0; i < m_numLayers; i++)
        {
            glBindTexture(GL_TEXTURE_2D, m_colorLayerTexture[i]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
        }

        glGenTextures(m_numLayers, m_depthLayerTexture);
        for (int i = 0; i < m_numLayers; i++)
        {
            glBindTexture(GL_TEXTURE_2D, m_depthLayerTexture[i]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, m_frameBufferWidth, m_frameBufferHeight);
        }

        glGenTextures(m_numLayers, m_centerLayerTexture);
        for (int i = 0; i < m_numLayers; i++)
        {
            glBindTexture(GL_TEXTURE_2D, m_centerLayerTexture[i]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
        }

        glGenTextures(m_numLayers, m_positionLayerTexture);
        for (int i = 0; i < m_numLayers; i++)
        {
            glBindTexture(GL_TEXTURE_2D, m_positionLayerTexture[i]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
        }

        glGenVertexArrays(1, &m_quadVao);
        glBindVertexArray(m_quadVao);
        glGenBuffers(1, &m_quadVbo);
        glBindBuffer(GL_ARRAY_BUFFER, m_quadVbo);
        float quadVertices[] = {
            // positions   // texCoords
            -1.0f, 1.0f, 0.0f, 1.0f,
            -1.0f, -1.0f, 0.0f, 0.0f,
            1.0f, -1.0f, 1.0f, 0.0f,

            -1.0f, 1.0f, 0.0f, 1.0f,
            1.0f, -1.0f, 1.0f, 0.0f,
            1.0f, 1.0f, 1.0f, 1.0f};
        glBufferData(GL_ARRAY_BUFFER, sizeof(quadVertices), &quadVertices, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void *)(2 * sizeof(float)));

        glGenFramebuffers(1, &m_fbo);

        glGenFramebuffers(1, &m_debugFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, m_debugFbo);
        glGenTextures(1, &m_debugTexture);
        glBindTexture(GL_TEXTURE_2D, m_debugTexture);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, m_frameBufferWidth, m_frameBufferHeight);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_debugTexture, 0);
        glGenTextures(1, &m_debugDepthBuffer);
        glBindTexture(GL_TEXTURE_2D, m_debugDepthBuffer);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT24, m_frameBufferWidth, m_frameBufferHeight);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_debugDepthBuffer, 0);

        glBindTexture(GL_TEXTURE_2D, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);

    }

    PointCloudPeeling::~PointCloudPeeling()
    {
        glDeleteTextures(2, m_depthBufferTexture);
        glDeleteTextures(m_numLayers, m_colorLayerTexture);
        glDeleteTextures(m_numLayers, m_depthLayerTexture);
        glDeleteTextures(m_numLayers, m_centerLayerTexture);
        glDeleteTextures(1, &m_debugTexture);
        glDeleteTextures(1, &m_debugDepthBuffer);

        glDeleteBuffers(1, &m_quadVbo);
        glDeleteVertexArrays(1, &m_quadVao);
        glDeleteFramebuffers(1, &m_fbo);
        glDeleteFramebuffers(1, &m_debugFbo);

        delete[] m_colorLayerTexture;
        delete[] m_depthLayerTexture;
        delete[] m_centerLayerTexture;
        delete[] m_positionLayerTexture;
    }

    void PointCloudPeeling::initShaderProgram()
    {
        auto vertexShader = glCreateShader(GL_VERTEX_SHADER);
        auto vertexSourceStr = std::string(PEEL_VERT_STR);
        const char *vertexSource = vertexSourceStr.c_str();
        glShaderSource(vertexShader, 1, &vertexSource, nullptr);
        glCompileShader(vertexShader);
        if (!checkShader(vertexShader, GL_VERTEX_SHADER))
        {
            throw std::runtime_error("Vertex shader compilation failed");
        }

        auto fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
        auto fragmentSourceStr = std::string(PEEL_FRAG_STR);
        const char *fragmentSource = fragmentSourceStr.c_str();
        glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
        glCompileShader(fragmentShader);
        if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER))
        {
            throw std::runtime_error("Fragment shader compilation failed");
        }

        m_peelingProgram = glCreateProgram();
        glAttachShader(m_peelingProgram, vertexShader);
        glAttachShader(m_peelingProgram, fragmentShader);

        glLinkProgram(m_peelingProgram);

        if (!checkProgram(m_peelingProgram))
        {
            throw std::runtime_error("Shader program linking failed");
        }

        glDetachShader(m_peelingProgram, vertexShader);
        glDetachShader(m_peelingProgram, fragmentShader);
        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);

        // set persistent uniforms
        glUseProgram(m_peelingProgram);
        const auto depthMapLoc = glGetUniformLocation(m_peelingProgram, "depthMap");
        glUniform1i(depthMapLoc, 0);
        const auto widthLoc = glGetUniformLocation(m_peelingProgram, "viewportWidth");
        glUniform1i(widthLoc, static_cast<float>(m_frameBufferWidth));
        const auto heightLoc = glGetUniformLocation(m_peelingProgram, "viewportHeight");
        glUniform1i(heightLoc, static_cast<float>(m_frameBufferHeight));
        glUseProgram(0);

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
        fragmentSourceStr = std::string(INTERPOLATE_FRAG_STR);
        replace(fragmentSourceStr, "$num_layers$", std::to_string(m_numLayers));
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

        // set persistent uniforms
        int currTextureUnit = 0;
        glUseProgram(m_finalPassProgram);
        for(int i = 0; i < m_numLayers; i++)
        {   
            const std::string currTexName = "colorTexture[" + std::to_string(i) + "]";
            const auto textureLoc = glGetUniformLocation(m_finalPassProgram, currTexName.c_str());
            glUniform1i(textureLoc, currTextureUnit);
            currTextureUnit++;
        }

        for(int i = 0; i < m_numLayers; i++)
        {   
            const std::string currTexName = "depthTexture[" + std::to_string(i) + "]";
            const auto textureLoc = glGetUniformLocation(m_finalPassProgram, currTexName.c_str());
            glUniform1i(textureLoc, currTextureUnit);
            currTextureUnit++;
        }

        for(int i = 0; i < m_numLayers; i++)
        {   
            const std::string currTexName = "centerTexture[" + std::to_string(i) + "]";
            const auto textureLoc = glGetUniformLocation(m_finalPassProgram, currTexName.c_str());
            glUniform1i(textureLoc, currTextureUnit);
            currTextureUnit++;
        }

        for(int i = 0; i < m_numLayers; i++)
        {   
            const std::string currTexName = "positionTexture[" + std::to_string(i) + "]";
            const auto textureLoc = glGetUniformLocation(m_finalPassProgram, currTexName.c_str());
            glUniform1i(textureLoc, currTextureUnit);
            currTextureUnit++;
        }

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
        fragmentSourceStr = std::string(COPY_FRAG_STR);
        replace(fragmentSourceStr, "$num_layers$", std::to_string(m_numLayers));
        fragmentSource = fragmentSourceStr.c_str();
        glShaderSource(fragmentShader, 1, &fragmentSource, nullptr);
        glCompileShader(fragmentShader);
        if (!checkShader(fragmentShader, GL_FRAGMENT_SHADER))
        {
            throw std::runtime_error("Fragment shader compilation failed");
        }

        m_copyProgram = glCreateProgram();
        glAttachShader(m_copyProgram, vertexShader);
        glAttachShader(m_copyProgram, fragmentShader);

        glLinkProgram(m_copyProgram);

        if (!checkProgram(m_copyProgram))
        {
            throw std::runtime_error("Shader program linking failed");
        }

        glDetachShader(m_copyProgram, vertexShader);
        glDetachShader(m_copyProgram, fragmentShader);
        glDeleteShader(vertexShader);
        glDeleteShader(fragmentShader);

        glUseProgram(0);
    }

    void PointCloudPeeling::render(const glm::mat4 &modelview, const glm::mat4 &projection) const
    {
        int firstPass = 1;

        // peeling passes
        glUseProgram(m_peelingProgram);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_FRONT);
        for(int i = 0; i < m_numLayers; i++)
        {
            const auto depthBuffer = m_depthBufferTexture[i%2];
            const auto compareDepthBuffer = m_depthBufferTexture[(i+1)%2];

            const auto colorTargetTexture = m_colorLayerTexture[i];
            const auto depthTargetTexture = m_depthLayerTexture[i];
            const auto positionTargetTexture = m_positionLayerTexture[i];
            const auto centerTargetTexture = m_centerLayerTexture[i];

            glBindFramebuffer(GL_FRAMEBUFFER, m_fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colorTargetTexture, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, depthTargetTexture, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, centerTargetTexture, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT3, GL_TEXTURE_2D, positionTargetTexture, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthBuffer, 0);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, compareDepthBuffer);
            GLenum drawBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3};
            glDrawBuffers(4, drawBuffers);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

            // uniforms
            const auto modelviewLoc = glGetUniformLocation(m_peelingProgram, "modelview");
            glUniformMatrix4fv(modelviewLoc, 1, GL_FALSE, glm::value_ptr(modelview));
            const auto projectionLoc = glGetUniformLocation(m_peelingProgram, "projection");
            glUniformMatrix4fv(projectionLoc, 1, GL_FALSE, glm::value_ptr(projection));
            const auto firstpassLoc = glGetUniformLocation(m_peelingProgram, "firstPass");
            glUniform1i(firstpassLoc, firstPass);

            firstPass = 0;
            
            glBindVertexArray(m_vao);
            glDrawArraysInstanced(GL_TRIANGLE_FAN, 0, (m_fans + 1) * 3, m_points.size());
        }
        glBindFramebuffer(GL_FRAMEBUFFER, m_debugFbo);
        
        // interpolation passes
        glUseProgram(m_finalPassProgram);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        int currTextureUnit = 0;
        for(int i = 0; i < m_numLayers; i++)
        {
            glActiveTexture(GL_TEXTURE0 + currTextureUnit);
            glBindTexture(GL_TEXTURE_2D, m_colorLayerTexture[i]);
            currTextureUnit++;
        }
        for(int i = 0; i < m_numLayers; i++)
        {
            glActiveTexture(GL_TEXTURE0 + currTextureUnit);
            glBindTexture(GL_TEXTURE_2D, m_depthLayerTexture[i]);
            currTextureUnit++;
        }
        for(int i = 0; i < m_numLayers; i++)
        {
            glActiveTexture(GL_TEXTURE0 + currTextureUnit);
            glBindTexture(GL_TEXTURE_2D, m_centerLayerTexture[i]);
            currTextureUnit++;
        }
        for(int i = 0; i < m_numLayers; i++)
        {
            glActiveTexture(GL_TEXTURE0 + currTextureUnit);
            glBindTexture(GL_TEXTURE_2D, m_positionLayerTexture[i]);
            currTextureUnit++;
        }
        glBindVertexArray(m_quadVao);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glUseProgram(m_copyProgram);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_debugTexture);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
} // namespace splatting