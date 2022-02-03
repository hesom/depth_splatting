#pragma once

#include "pointcloud.h"

namespace splatting {
class HistogramSplatting : public PointCloud {
private:

    GLuint m_zMinMaxTexture;
    GLuint m_minmaxFbo;
    GLuint m_histTexture;
    GLuint m_probabilityTexture;
    GLuint m_histInfoTexture;
    GLuint m_histInfoFbo;
    GLuint m_histCounterFbo;
    GLuint m_histCounterTexture;
    const size_t m_histSize = 256;

    // [12, 5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 4, 1]
    // [1,                      0,                  0,                     1]
    // [1                                                                  1]
    
    // vec4(z, links, rechts, x)

    GLuint m_visibilityPassProgram;
    GLuint m_histPassProgram;
    GLuint m_clearProgram;
    GLuint m_minmaxPassProgram;
    GLuint m_finalPassProgram;
    GLuint m_depthAccTexture;
    GLuint m_colorAccTexture;
    GLuint m_counterTexture;
    GLuint m_normalTexture;
    GLuint m_fbo;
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
    HistogramSplatting(int fbWidth, int fbHeight);
    HistogramSplatting(const std::vector<Point> &points, int fbWidth, int fbHeight);
    HistogramSplatting(const std::string &filePath, int fbWidth, int fbHeight);
    virtual ~HistogramSplatting();

    virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;
    virtual void saveDepthToImage(const std::string& filename) override;
    virtual void saveColorToImage(const std::string &filename) override;
};
}