#version 450 core

smooth in vec4 vPos;

layout(location = 0) uniform sampler2D zMinMaxTexture;
uniform layout(binding = 0, r32ui) restrict uimage2DArray histTexture;
uniform int numArrayLayers;
uniform float dz;

layout(location = 0) out vec4 color;

void main() {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    vec2 zMinMax = texelFetch(zMinMaxTexture, coords, 0).xy;
    float zMin = -zMinMax.x;
    float zMax = zMinMax.y;
    // float dz = (zMax - zMin) / float(numArrayLayers);

    float z = -vPos.z;
    // compute correct bin
    int binIdx = int(clamp((z - zMin) / dz, 0, numArrayLayers));

    uint curr = imageAtomicAdd(histTexture, ivec3(coords, binIdx), 1);

    color = vec4(1.0f);
}