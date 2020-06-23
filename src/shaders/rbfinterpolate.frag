#version 450 core

#define NUM_LAYERS $num_layers$
in vec2 TexCoords;

uniform sampler2D colorTexture[NUM_LAYERS];
uniform sampler2D normalTexture[NUM_LAYERS];
uniform sampler2D centerTexture[NUM_LAYERS];
uniform sampler2D positionTexture[NUM_LAYERS];

out vec4 fcolor;

const float epsilon = 0.01;

float near = 0.01;
float far = 8.0;

float psi(float r) {
  if (r < 1) {
    return 0;
  }
  return exp(-1 / (1 - r * r));
}

void main() {
  // dummy
  vec3 center[NUM_LAYERS];
  vec3 position[NUM_LAYERS];
  vec3 color[NUM_LAYERS];
  vec3 normal[NUM_LAYERS];

  for (int i = 0; i < NUM_LAYERS) {
    center[i] = texture(centerTexture[i].xyz, TexCoords);
    position[i] = texture(positionTexture[i].xyz, TexCoords);
    color[i] = texture(colorTexture[i].rgb, TexCoords);
    normal[i] = texture(normalTexture[i].xyz, TexCoords);
  }

  const vec4 col0 = vec4(psi(distance(center[0].xy, center[0].xy)), psi(distance(center[0].xy, center[1].xy)),
                         psi(distance(center[0].xy, center[2].xy)), psi(distance(center[0].xy, center[3].xy)));
  const vec4 col1 = vec4(psi(distance(center[1].xy, center[0].xy)), psi(distance(center[1].xy, center[1].xy)),
                         psi(distance(center[1].xy, center[2].xy)), psi(distance(center[1].xy, center[3].xy)));
  const vec4 col2 = vec4(psi(distance(center[2].xy, center[0].xy)), psi(distance(center[2].xy, center[1].xy)),
                         psi(distance(center[2].xy, center[2].xy)), psi(distance(center[2].xy, center[3].xy)));
  const vec4 col3 = vec4(psi(distance(center[3].xy, center[0].xy)), psi(distance(center[3].xy, center[1].xy)),
                         psi(distance(center[3].xy, center[2].xy)), psi(distance(center[3].xy, center[3].xy)));

  const mat4 rbfMat = mat4(col0, col1, col2, col3);
  const vec4 f = -vec4(center[0].z, center[1].z, center[2].z, center[3].z);

  const vec4 weights = inverse(rbfMat) * f;
}