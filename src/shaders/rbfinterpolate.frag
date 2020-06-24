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
  if (r > 1.0) {
    return 0;
  }
  return exp(-1 / (1 - r * r));
}

void main() {
  // dummy
  vec3 center[NUM_LAYERS];
  vec3 position[NUM_LAYERS];
  vec4 color[NUM_LAYERS];
  vec3 normal[NUM_LAYERS];

  for (int i = 0; i < NUM_LAYERS; i++) {
    center[i] = texture(centerTexture[i], TexCoords).xyz;
    position[i] = texture(positionTexture[i], TexCoords).xyz;
    // color[i] = texture(colorTexture[i], TexCoords).rgba;
    // normal[i] = texture(normalTexture[i], TexCoords).xyz;
  }
  const vec4 f = -vec4(center[0].z, center[1].z, center[2].z, center[3].z);

  vec3 dists = vec3(distance(f.x, f.y), distance(f.x, f.z), distance(f.x, f.w));
  float pos0Depth = -position[0].z;
  float d = pos0Depth;
  if (all(greaterThan(f, vec4(0.0))) && all(lessThan(dists, vec3(epsilon)))) {
    const vec4 col0 = vec4(exp(-1), psi(distance(center[0].xy, center[1].xy)),
                           psi(distance(center[0].xy, center[2].xy)), psi(distance(center[0].xy, center[3].xy)));
    const vec4 col1 = vec4(psi(distance(center[1].xy, center[0].xy)), exp(-1),
                           psi(distance(center[1].xy, center[2].xy)), psi(distance(center[1].xy, center[3].xy)));
    const vec4 col2 = vec4(psi(distance(center[2].xy, center[0].xy)), psi(distance(center[2].xy, center[1].xy)),
                           exp(-1), psi(distance(center[2].xy, center[3].xy)));
    const vec4 col3 = vec4(psi(distance(center[3].xy, center[0].xy)), psi(distance(center[3].xy, center[1].xy)),
                           psi(distance(center[3].xy, center[2].xy)), exp(-1));

    const mat4 rbfMat = mat4(col0, col1, col2, col3);

    const vec4 weights = inverse(rbfMat) * f;

    // we assume all positions have the same xy coordinates
    const vec4 s = vec4(psi(distance(position[0].xy, center[0].xy)), psi(distance(position[0].xy, center[1].xy)),
                        psi(distance(position[0].xy, center[2].xy)), psi(distance(position[0].xy, center[3].xy)));

    d = dot(weights, s);
  } else {
    d = pos0Depth;
  }

  fcolor = vec4(vec3(abs(d - pos0Depth)), 1.0);
  fcolor = vec4(d, d, d, pos0Depth);
  // fcolor = vec4(dists, 0.0f);
}