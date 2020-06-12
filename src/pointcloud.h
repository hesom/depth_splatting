#pragma once

#include <vector>
#include <string>

#include <glad/glad.h>

#include "renderable.h"
#include "types.h"

namespace splatting
{
    struct Point
    {
        float3 position;
        float3 normal;
        uchar3 color;
        float confidence;
        float radius;
    };

    class PointCloud : public IRenderable
    {
    protected:
        std::vector<Point> m_points;
        GLuint m_vbo{};
        GLuint m_instance_vbo{}; // vbo with vertices of single point
        const int m_fans = 100;
        const float radius = 1.0f;
        GLuint m_vao{};
        GLuint m_program{};
        virtual void initBuffers();
        virtual void initShaderProgram();
        virtual std::string getVertexShaderSource() const;
        virtual std::string getFragmentShaderSource() const;
        virtual std::string getGeometryShaderSource() const;
        std::vector<Point> readPLY(const std::string &path);
        virtual void setUniformVariables(const glm::mat4& modelview, const glm::mat4& projection) const;

    public:
        PointCloud();
        PointCloud(const std::vector<Point> &points);
        PointCloud(const std::string &filePath);
        virtual ~PointCloud();

        auto getPoints() const { return m_points; }
        size_t size() const { return m_points.size(); }


        template <typename Container>
        void setPoints(const Container &points)
        {
            m_points = std::vector<Point>(points.begin(), points.end());
        }

        virtual void render(const glm::mat4& modelview, const glm::mat4& projection) const override;
    };
} // namespace splatting
