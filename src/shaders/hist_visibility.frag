#version 450 core

smooth in vec2 TexCoords;   // not needed, probably optimized out

layout(location=0) uniform sampler2D zMinMaxTexture;
layout(location=1) uniform sampler2D histCounterTexture;
uniform layout(binding = 0, r32ui) uimage2DArray histTexture;
uniform layout(binding = 1, r32f) restrict image2DArray probabilityTexture;

uniform int histSize;
uniform float dz;
uniform float histThreshold;
uniform int useProbability;

layout(location=0) out vec4 binInfo;

float sumHistLevel(ivec2 coords, int i){
    float sum = 0;
    // unrolling the loop because of performance (maybe)
    sum += imageLoad(histTexture, ivec3(coords + ivec2(0, 1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(1, 0), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(1, 1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(0, -1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, 0), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, -1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, 1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(1, -1), i)).r;

    return sum / 8.0;
}

float sumProbability(ivec2 coords, int i){
    float sum = 0;
    // unrolling the loop because of performance (maybe)
    sum += imageLoad(histTexture, ivec3(coords + ivec2(0, 1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(1, 0), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(1, 1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(0, -1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, 0), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, -1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(-1, 1), i)).r;
    sum += imageLoad(histTexture, ivec3(coords + ivec2(1, -1), i)).r;

    return sum / 8.0;
}

void main() {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    vec2 zMinMax = texelFetch(zMinMaxTexture, coords, 0).xy;
    float histCounter = texelFetch(histCounterTexture, coords, 0).x;

    const float zMin = -zMinMax.r;
    const float zMax = zMinMax.g;
    
    float currBinCenter = zMin - 0.5*dz;
    float closestGoodBin = currBinCenter;
    bool found = false;
    float furthestOccupiedBin = currBinCenter;
    // this traverses the histogram from near fragments to far fragments
    for(int i = 0; i < histSize-1; i++){
        uint num_fragments = imageLoad(histTexture, ivec3(coords, i)).r + imageLoad(histTexture, ivec3(coords, i+1)).r;
        float probability = imageLoad(probabilityTexture, ivec3(coords, i)).r + imageLoad(probabilityTexture, ivec3(coords, i+1)).r;

        if(num_fragments > 1){
            furthestOccupiedBin = currBinCenter;
        }

        if(!found && (num_fragments > 1 && (probability >= histThreshold || useProbability == 0))){
            found = true;
            closestGoodBin = currBinCenter;
        }
        currBinCenter += dz;
    }

    if(!found && histCounter > 0){
        binInfo = vec4(furthestOccupiedBin - dz, zMin, zMax, 2*dz);
    }else if(!found){
        uint num_fragments = imageLoad(histTexture, ivec3(coords, 1)).r;
        binInfo = vec4(-1.0);
    }else{
        binInfo = vec4(closestGoodBin, zMin, zMax, 2*dz);
    }
}