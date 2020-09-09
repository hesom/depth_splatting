#pragma once
#include <memory>

#include <glm/glm.hpp>

#include "renderable.h"
#include "pointcloud.h"

namespace splatting{
    std::unique_ptr<Point> getPointsFromDirection(const std::unique_ptr<IRenderable>& obj, glm::mat4 &modelview);
}
