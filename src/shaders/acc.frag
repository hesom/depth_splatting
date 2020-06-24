#version 450 core
#extension GL_NV_shader_atomic_float : require
#extension GL_NV_fragment_shader_interlock : require

in vec3 vColor;
layout(pixel_interlock_unordered) in;

uniform layout(binding = 0, rgba32f) coherent restrict image2DArray depthAccTexture;
uniform layout(binding = 1, rgba32f) coherent restrict image2DArray colorAccTexture;
uniform layout(binding = 2, r32ui) coherent restrict uimage2D pointerTexture;

out vec4 fcolor;

void main() {

  ivec2 coords = ivec2(gl_FragCoord.xy);
  
  uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
  imageStore(colorAccTexture, ivec3(coords, pointer), vec4(vColor, 1.0));
  discard;
  
  /*
  beginInvocationInterlockNV();
  vec4 color = imageLoad(colorAccTexture, ivec3(coords, 0));
  imageStore(colorAccTexture, ivec3(coords, 0), color + vec4(vColor, 1.0));
  uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
  endInvocationInterlockNV();

  memoryBarrier();

  pointer = imageLoad(pointerTexture, coords).r;
  vec4 accColor = imageLoad(colorAccTexture, ivec3(coords, 0));
  accColor /= pointer;

  fcolor = accColor;
  */
}