#pragma once

#include "pointcloud.h"

namespace splatting
{
    class PointCloudEwa : public PointCloud
    {
    private:
        GLuint m_visibilityPassProgram;
        GLuint m_finalPassProgram;
        GLuint m_depthAccTexture;
        GLuint m_depthBuffer;
        GLuint m_colorAccTexture;
        GLuint m_counterTexture;
        GLuint m_fbo;
        GLuint m_quadVao;
        GLuint m_quadVbo;
        int m_frameBufferWidth;
        int m_frameBufferHeight;

    protected:
        virtual void initBuffers() override;
        virtual void initShaderProgram() override;
        virtual std::string getVertexShaderSource() const override;
        virtual std::string getFragmentShaderSource() const override;
        virtual void setUniformVariables(const glm::mat4& modelview, const glm::mat4& projection) const override;

    public:
        PointCloudEwa(int fbWidth, int fbHeight);
        PointCloudEwa(const std::vector<Point> &points, int fbWidth, int fbHeight);
        PointCloudEwa(const std::string &filePath, int fbWidth, int fbHeight);
        virtual ~PointCloudEwa();

        virtual void render(const glm::mat4& modelview, const glm::mat4& projection) const override;
    };
} // namespace splatting