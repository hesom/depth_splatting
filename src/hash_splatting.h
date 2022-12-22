#pragma once

#include "pointcloud.h"

namespace splatting {
class HashSplatting : public PointCloud {
private:

    GLuint m_zMinMaxTexture;
    GLuint m_minmaxFbo;
    GLuint m_binIdxFbo;
    GLuint m_binIdxTexture;
    GLuint m_probabilityTexture;
    GLuint m_histColorTexture;
    GLuint m_histNormalTexture;
    GLuint m_histDepthTexture;
    GLuint m_hashTableTexture;
    GLuint m_encodeTexture;
    const size_t m_histBits = 6;

    GLuint m_visibilityPassProgram;
    GLuint m_histPassProgram;
    GLuint m_minmaxPassProgram;
    GLuint m_counterTexture;
    GLuint m_quadVao;
    GLuint m_quadVbo;

    GLuint m_copyProgram;
    GLuint m_debugFbo;
    GLuint m_debugTexture;
    GLuint m_debugDepthBuffer;

protected:
    virtual void initBuffers() override;
    virtual void initShaderProgram() override;
    virtual std::string getVertexShaderSource() const override;
    virtual std::string getFragmentShaderSource() const override;
    virtual void setUniformVariables(const glm::mat4 &modelview, const glm::mat4 &projection) const override;

public:
    HashSplatting(int fbWidth, int fbHeight);
    HashSplatting(const std::vector<Point> &points, int fbWidth, int fbHeight);
    HashSplatting(const std::string &filePath, int fbWidth, int fbHeight);
    virtual ~HashSplatting();

    virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;
    virtual void saveDepthToImage(const std::string& filename) override;
    virtual void saveColorToImage(const std::string &filename) override;
};
}