#pragma once

namespace splatting {
struct float2 {
  float x, y;
};
struct float3 {
  float x, y, z;
};
struct float4 {
  float x, y, z, w;

  operator glm::vec4() const {
    return glm::vec4(x, y, z, w);
  }
};
struct double3 {
  double x, y, z;
};
struct uint3 {
  uint32_t x, y, z;
};
struct uint4 {
  uint32_t x, y, z, w;
};
struct uchar3 {
  unsigned char r, g, b;
};
struct uchar4 {
  unsigned char r, g, b, a;
};
} // namespace splatting
