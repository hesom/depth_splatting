#version 450 core

#extension GL_ARB_fragment_shader_interlock : require

layout(pixel_interlock_unordered) in;

smooth in vec3 vColor;
smooth in vec3 viewPos;
smooth in vec3 worldPos;
flat in vec3 viewCenter;
flat in vec3 viewNormal;
flat in uint instanceId;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

layout(location = 0) uniform sampler2D depthBuffer;

uniform int viewportWidth;
uniform int viewportHeight;

const float eps = 0.1;
const float near = 0.01;
const float far = 8.0;

layout(location = 0) out vec4 vPos;
layout(location = 1) out vec4 wPos;

float LinearizeDepth(float depth) {
  float z = depth * 2.0 - 1.0; // back to NDC
  return (2.0 * near * far) / (far + near - z * (far - near));
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  float d = texture(depthBuffer, uv).x;

  d = LinearizeDepth(d);

  float fragZ = LinearizeDepth(gl_FragCoord.z);

  // beginInvocationInterlockARB();
  if (fragZ < d && fragZ > d - eps) {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
    imageStore(indexTexture, ivec3(coords, pointer), uvec4(instanceId));
    wPos = vec4(worldPos, 1.0);
    vPos = vec4(viewPos, 1.0);
  } else {
    discard;
  }
  // endInvocationInterlockARB();
}