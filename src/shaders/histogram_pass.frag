#version 450 core

smooth in vec4 vPos;

uniform layout(binding = 0, r32ui) restrict uimage2DArray histTexture;
uniform int numArrayLayers;
uniform float zMax;
uniform float zMin;

// width of bin
const float dz = (zMax - zMin) / float(numArrayLayers);

void main() {

    float z = -vPos.z;
    // compute correct bin
    int binIdx = int(clamp((z - zMin) / dz, 0, numArrayLayers));
    ivec2 coords = ivec2(gl_FragCoord.xy);

    imageAtomicAdd(histTexture, ivec3(coords, binIdx), 1);
}