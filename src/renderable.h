#pragma once

#include <glm/glm.hpp>

namespace splatting
{
    class IRenderable
    {
    private:
        glm::mat4 m_transformation;

    public:
        virtual ~IRenderable(){ };

        virtual void render(const glm::mat4& modelview, const glm::mat4& projection) const = 0;
    };
} // namespace splatting
