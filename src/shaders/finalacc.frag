#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

uniform layout(location = 0) sampler2D positionTexture;

uniform int viewportWidth;
uniform int viewportHeight;

struct Point {
  vec4 position;
  vec4 normal;
  vec4 covariance1;
  vec4 covariance2;
  vec4 color;
  float confidence;
  float radius;
};

layout(std430, binding = 0) buffer shader_data { Point points[]; };

out vec4 fcolor;

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  uint pointer = imageLoad(pointerTexture, coords).r;

  vec4 acc = vec4(0);
  for (int i = 0; i < pointer; i++) {
    uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
    acc += vec4(id);
  }

  acc /= pointer;

  uint id = imageLoad(indexTexture, ivec3(coords, 0)).r;
  vec4 color;
  Point p = points[id];
  if (id == 0) { // this makes the first point invisible but whatever
    color = vec4(0);
  } else {
    color = p.color;
  }

  fcolor = color;
}