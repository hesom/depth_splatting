#version 450 core

in vec2 TexCoords;

layout(location = 0) uniform sampler2D refTex;
layout(location = 1) uniform sampler2D compTex;
layout(location = 2) uniform sampler1D cmapTex;

uniform int viewportWidth;
uniform int viewportHeight;

out vec4 fcolor;

const float scale = 1.0/(2e-2);

void main() {
  vec2 pos = gl_FragCoord.xy / vec2(viewportWidth, viewportHeight);
  float ref = texture(refTex, TexCoords).r;
  float comp = texture(compTex, TexCoords).r;

  bool zero = (ref == 0 || comp == 0);
  float dist = abs(ref - comp);
  vec4 mappedColor = texture(cmapTex, scale * dist);

  if (pos.x > 0.95) {
    fcolor = texture(cmapTex, pos.y);
  } else {
    if (zero || dist > 0.1) {
      fcolor = vec4(0.0, 0.0, 0.0, 1.0);
    } else if (any(isnan(comp)) || any(isinf(comp))) {
      fcolor = vec4(0.0, 1.0, 0.0, 1.0);
    } else {
      fcolor = mappedColor;
    }
  }
}