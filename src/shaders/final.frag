#version 450 core

out vec4 FragColor;

in vec2 TexCoords;

layout(location = 0) uniform sampler2D colorAccTexture;
layout(location = 1) uniform sampler2D depthAccTexture;
layout(location = 2) uniform sampler2D counterTexture;
layout(location = 3) uniform sampler2D normalTexture;

uniform int showNormals;

float LinearizeDepth(vec2 uv) {
  float far = 8.0f;
  float near = 0.01f;
  float z = texture(depthAccTexture, uv).x;
  float counter = texture(counterTexture, TexCoords).r;
  z /= counter;
  z = z * 2.0 - 1.0; // back to NDC
  return (2.0 * near * far) / (far + near - z * (far - near));
}

void main() {
  vec4 color = texture(colorAccTexture, TexCoords);
  float counter = texture(counterTexture, TexCoords).r;
  float d = texture(depthAccTexture, TexCoords).r;
  color /= counter;
  d = LinearizeDepth(TexCoords);
  if (isinf(d) || isnan(d)) {
    d = 0;
  }

  FragColor = color;
  // uncomment to per-pixel visualize overdraw
  // FragColor = vec4(counter / 20);
  gl_FragDepth = d;
  if (showNormals != 0) {
    vec3 normal = texture(normalTexture, TexCoords).xyz;
    normal /= counter;
    normal = normalize(normal);
    FragColor = vec4(0.5 * (normal + 1), 1.0);
  } else {
    FragColor = vec4(vec3(d), 1.0);
  }
}