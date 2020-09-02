#version 450 core

// #extension GL_ARB_fragment_shader_interlock : require
// layout(pixel_interlock_unordered) in;

smooth in vec3 vColor;
smooth in vec3 viewPos;
smooth in vec3 worldPos;
flat in vec3 viewCenter;
flat in vec3 viewNormal;
flat in uint instanceId;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

layout(location = 0) out vec4 vPos;
layout(location = 1) out vec4 wPos;

void main() {

  // beginInvocationInterlockARB();

  ivec2 coords = ivec2(gl_FragCoord.xy);

  uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
  imageStore(indexTexture, ivec3(coords, pointer), uvec4(instanceId));
  wPos = vec4(worldPos, 1.0);
  vPos = vec4(viewPos, 1.0);

  // endInvocationInterlockARB();
}