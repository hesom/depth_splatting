#pragma once

#include "pointcloud.h"

namespace splatting
{
    class PointCloudAcc : public PointCloud
    {
    private:
        GLuint m_depthAccTexture;
        GLuint m_colorAccTexture;
        GLuint m_accCountTexture;
        int m_frameBufferWidth;
        int m_frameBufferHeight;

    protected:
        virtual void initBuffers() override;
        virtual std::string getVertexShaderSource() const override;
        virtual std::string getFragmentShaderSource() const override;

    public:
        PointCloudAcc(int fbWidth, int fbHeight);
        PointCloudAcc(const std::vector<Point> &points, int fbWidth, int fbHeight);
        PointCloudAcc(const std::string &filePath, int fbWidth, int fbHeight);
        virtual ~PointCloudAcc();

        virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) const override;
    };
} // namespace splatting
