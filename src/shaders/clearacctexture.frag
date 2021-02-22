#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

void main() {
  ivec2 coords = ivec2(gl_FragCoord.xy);
  imageStore(pointerTexture, coords, uvec4(0, 0, 0, 0));

  for(int i = 0; i < 128; i++){
    imageStore(indexTexture, ivec3(coords, i), uvec4(0, 0, 0, 0));
  }

  discard;
}