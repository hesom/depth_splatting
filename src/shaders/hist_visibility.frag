#version 450 core

smooth in vec2 TexCoords;   // not needed, probably optimized out

layout(location=0) uniform sampler2D zMinMaxTexture;
uniform layout(binding = 0, r32ui) uimage2DArray histTexture;

uniform int histSize;
uniform float dz;
uniform uint histThreshold;

layout(location=0) out vec4 binInfo;

void main() {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    vec2 zMinMax = texelFetch(zMinMaxTexture, coords, 0).xy;
    const float zMin = -zMinMax.r;
    const float zMax = zMinMax.g;
    
    float currBinCenter = zMin - 0.5*dz;
    float closestGoodBin = currBinCenter;
    bool found = false;
    // this traverses the histogram from near fragments to far fragments
    for(int i = 0; i < histSize; i++){
        uint num_fragments = imageLoad(histTexture, ivec3(coords, i)).r;

        float sum = 0;
        {
            // unrolling the loop because of performance (maybe)
            sum += imageLoad(histTexture, ivec3(coords + ivec2(0, 1), i)).r;
            sum += imageLoad(histTexture, ivec3(coords + ivec2(1, 0), i)).r;
            sum += imageLoad(histTexture, ivec3(coords + ivec2(1, 1), i)).r;
            sum += imageLoad(histTexture, ivec3(coords + ivec2(0, -1), i)).r;
            sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, 0), i)).r;
            sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, -1), i)).r;
            sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, 1), i)).r;
            sum += imageLoad(histTexture, ivec3(coords + ivec2(1, -1), i)).r;
        }
        sum /= 8.0;

        float diff = sum - num_fragments;

        if(!found && num_fragments > histThreshold){
            found = true;
            closestGoodBin = currBinCenter;
        }
        currBinCenter += dz;
    }

    if(!found){
        uint num_fragments = imageLoad(histTexture, ivec3(coords, 1)).r;
        binInfo = vec4(-1.0);
    }else{
        binInfo = vec4(closestGoodBin, zMin, zMax, dz);
    }
}