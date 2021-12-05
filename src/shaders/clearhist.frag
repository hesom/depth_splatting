#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, r32ui) restrict uimage2DArray histTexture;
uniform int histSize;

void main() {
  ivec2 coords = ivec2(gl_FragCoord.xy);
  for(int i = 0; i < histSize; i++){
    imageStore(histTexture, ivec3(coords, i), uvec4(0));
  }
  discard;
}