#pragma once

#include "pointcloud.h"

namespace splatting
{
    class PointCloudPeeling : public PointCloud
    {
    private:
        GLuint m_depthBufferTexture[2];
        GLuint *m_colorLayerTexture;
        GLuint *m_normalLayerTexture;
        GLuint *m_centerLayerTexture;
        GLuint *m_positionLayerTexture;
        unsigned int m_numLayers;
        int m_frameBufferWidth;
        int m_frameBufferHeight;
        GLuint m_fbo;
        GLuint m_quadVbo;
        GLuint m_quadVao;
        GLuint m_peelingProgram;
        GLuint m_finalPassProgram;
        GLuint m_copyProgram;
        GLuint m_debugFbo;
        GLuint m_debugTexture;
        GLuint m_debugDepthBuffer;

    protected:
        virtual void initBuffers() override;
        virtual void initShaderProgram() override;

    public:
        PointCloudPeeling(int fbWidth, int fbHeight, unsigned int numLayers);
        PointCloudPeeling(const std::vector<Point> &points, int fbWidth, int fbHeight, unsigned int numLayers);
        PointCloudPeeling(const std::string &filePath, int fbWidth, int fbHeight, unsigned int numLayers);
        virtual ~PointCloudPeeling();

        virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) const override;
    };
} // namespace splatting