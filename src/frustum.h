#pragma once

#include <glm/glm.hpp>
#include <glad/glad.h>
#include <string>
#include "types.h"
#include "renderable.h"
#include "utils.h"

#include "frustum.frag.h"
#include "frustum.vert.h"

namespace splatting {
class Frustum : public IRenderable{
private:
    glm::vec3 m_frontLeftBottom;
    glm::vec3 m_frontLeftTop;
    glm::vec3 m_frontRightBottom;
    glm::vec3 m_frontRightTop;
    glm::vec3 m_backLeftBottom;
    glm::vec3 m_backLeftTop;
    glm::vec3 m_backRightBottom;
    glm::vec3 m_backRightTop;

    const float m_size = 0.25f;

    GLuint m_vao;
    GLuint m_vbo;
    GLuint m_program;

public:
    Frustum(glm::mat4 projectionMatrix, glm::mat4 viewMatrix);
    ~Frustum();

    virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) override;

    virtual void saveDepthToImage(const std::string& filename) override {

    }
    virtual void saveColorToImage(const std::string &filename) override {

    }

};
} // namespace splatting
