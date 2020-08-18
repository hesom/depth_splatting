#include <iostream>
#include <memory>
#include <vector>
#include <string>

#include <glad/glad.h>

#include "renderable.h"

namespace splatting {
class Mesh : public IRenderable {
private:

    std::vector<float> m_vertices;
    GLuint m_vbo;
    GLuint m_vao;

    GLuint m_program;

public:
    Mesh(const std::string& filepath);

    virtual ~Mesh();

    virtual void render(const glm::mat4 &modelview, const glm::mat4 &projection) const override;
};
} // namespace splatting
