#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, rgba32f) coherent restrict image2DArray depthAccTexture;
uniform layout(binding = 1, rgba32f) coherent restrict image2DArray colorAccTexture;
uniform layout(binding = 2, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 3, rgba32f) coherent restrict image2DArray matTexture;

void main() {
  ivec2 coords = ivec2(gl_FragCoord.xy);
  imageStore(pointerTexture, coords, uvec4(0, 0, 0, 0));
  imageStore(depthAccTexture, ivec3(coords, 0), vec4(0, 0, 0, 0));
  imageStore(colorAccTexture, ivec3(coords, 0), vec4(0, 0, 0, 0));

  imageStore(matTexture, ivec3(coords, 0), vec4(0, 0, 0, 0));
  imageStore(matTexture, ivec3(coords, 1), vec4(0, 0, 0, 0));
  imageStore(matTexture, ivec3(coords, 2), vec4(0, 0, 0, 0));
  imageStore(matTexture, ivec3(coords, 3), vec4(0, 0, 0, 0));
  imageStore(matTexture, ivec3(coords, 4), vec4(0, 0, 0, 0));

  discard;
}