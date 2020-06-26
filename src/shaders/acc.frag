#version 450 core
#extension GL_NV_fragment_shader_interlock : require

in vec3 vColor;
// layout(pixel_interlock_ordered) in;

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

  if (gl_FragCoord.z < d) {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
    imageStore(colorAccTexture, ivec3(coords, pointer), vec4(vColor, 1.0));
    fcolor = vec4(1, 1, 1, 1);
  } else {
    discard;
  }

  // beginInvocationInterlockNV();
  // vec4 color = imageLoad(colorAccTexture, ivec3(coords, 0));
  // imageStore(colorAccTexture, ivec3(coords, 0), color + vec4(vColor, 1.0));
  // uint pointer = imageAtomicAdd(pointerTexture, coords, 1);
  // endInvocationInterlockNV();

  // pointer = imageLoad(pointerTexture, coords).r;

  // vec4 accColor = imageLoad(colorAccTexture, ivec3(coords, 0));

  // accColor /= pointer;

  // fcolor = accColor;
}