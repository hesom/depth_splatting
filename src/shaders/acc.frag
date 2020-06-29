#version 450 core
#extension GL_ARB_fragment_shader_interlock : require

layout(pixel_interlock_ordered) in;

smooth in vec3 vColor;
smooth in vec3 viewPos;
flat in vec3 viewCenter;
flat in vec3 viewNormal;

uniform layout(binding = 0, rgba32f) coherent restrict image2DArray depthAccTexture;
uniform layout(binding = 1, rgba32f) coherent restrict image2DArray colorAccTexture;
uniform layout(binding = 2, r32ui) coherent restrict uimage2D pointerTexture;

layout(location = 0) uniform sampler2D depthBuffer;

uniform int viewportWidth;
uniform int viewportHeight;

out vec4 fcolor;

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  float d = texture(depthBuffer, uv).x;

  // if (gl_FragCoord.z < d) {
  //   ivec2 coords = ivec2(gl_FragCoord.xy);

  //   uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
  //   imageStore(colorAccTexture, ivec3(coords, pointer), vec4(vColor, 1.0));
  //   fcolor = vec4(1, 1, 1, 1);
  // } else {
  //   discard;
  // }

  ivec2 coords = ivec2(gl_FragCoord.xy);
  beginInvocationInterlockARB();
  if (gl_FragCoord.z < d) {
    float depth = imageLoad(depthAccTexture, ivec3(coords, 0)).x;
    imageStore(depthAccTexture, ivec3(coords, 0), vec4(depth) - viewPos.z);
    uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
  }
  endInvocationInterlockARB();

  uint pointer = imageLoad(pointerTexture, coords).r;

  float depth = imageLoad(depthAccTexture, ivec3(coords, 0)).x;

  depth /= pointer;

  fcolor = vec4(depth);
}