#pragma once
#include <memory>
#include <vector>

#include <glm/glm.hpp>

#include "renderable.h"
#include "pointcloud.h"

namespace splatting{
    std::vector<Point> getPointsFromDirection(const std::unique_ptr<IRenderable>& obj, glm::mat4 &modelview);
}
