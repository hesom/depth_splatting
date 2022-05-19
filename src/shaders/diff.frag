#version 450 core

in vec2 TexCoords;

layout(location = 0) uniform sampler2D refTex;
layout(location = 1) uniform sampler2D compTex;
layout(location = 2) uniform sampler1D cmapTex;

uniform int viewportWidth;
uniform int viewportHeight;

uniform int normalDiff;

out vec4 fcolor;

const float scale = 1.0 / (2.0e-2);
const float angleScale = 1.0 / 30.0;

void main() {

  vec2 pos = gl_FragCoord.xy / vec2(viewportWidth, viewportHeight);
  bool zero = false;
  bool nan = false;
  vec4 mappedColor = vec4(0.0);
  if (normalDiff != 0) {
    vec3 ref = texture(refTex, TexCoords).xyz;
    vec3 comp = texture(compTex, TexCoords).xyz;
    zero = (length(ref) == 0 || length(comp) == 0);
    nan = any(isnan(comp)) || any(isinf(comp));
    float dist = degrees(acos(dot(normalize(ref), normalize(comp))));
    mappedColor = texture(cmapTex, angleScale * dist);
  } else {
    float ref = texture(refTex, TexCoords).r;
    float comp = texture(compTex, TexCoords).r;
    nan = any(isnan(comp)) || any(isinf(comp));
    zero = (ref == 0 || comp == 0);
    float dist = abs(ref - comp);
    mappedColor = texture(cmapTex, scale * (dist)); // + 0.5*(2.0e-2)));
  }

  if (pos.x > 0.95) {
    fcolor = texture(cmapTex, pos.y);
  } else {
    if (zero) {
      fcolor = vec4(0.0, 0.0, 0.0, 1.0);
    } else if (nan) {
      fcolor = vec4(0.0, 1.0, 0.0, 1.0);
    } else {
      fcolor = mappedColor;
    }
  }
}