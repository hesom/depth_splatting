#version 450 core

smooth in vec2 TexCoords;   // not needed, probably optimized out

layout(pixel_center_integer) in vec4 gl_FragCoord;

layout(location=0) uniform sampler2D binIdxTexture;
uniform layout(binding = 0, r32f) readonly restrict image2DArray probabilityTexture;
uniform layout(binding = 1, rgba16f) readonly restrict image2DArray colorTexture;
uniform layout(binding = 2, rgba16f) readonly restrict image2DArray normalTexture;
uniform layout(binding = 3, r32f) readonly restrict image2DArray depthTexture;
uniform layout(binding = 4, r32ui) readonly restrict uimage2DArray hashTableTexture;
uniform layout(binding = 5, r32ui) readonly restrict uimage2D encodeTexture;

uniform float dz;
uniform float histThreshold;
uniform int useProbability;

uniform uint hashBits;
uniform vec3 lightPos;
uniform int showNormals;
uniform int colormapCurvature;
uniform vec2 focal;
uniform vec2 c;
uniform int overlappingBins;
uniform int drawFarthest;

const vec3 lightColor = vec3(0.5f);

layout(location=0) out vec4 FragColor;

const uint hashSize = uint(pow(2, hashBits));
const uint emptyCell = hashSize;  // convention

uint hash(uint z){
  uint p = 2654435769;
  return (z*p) >> (32 - hashBits);
}

void main() {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    ivec3 binIdxData = ivec3(texelFetch(binIdxTexture, coords, 0).xyz);
    int closestBin = binIdxData.x;

    uint encoded = imageLoad(encodeTexture, coords).r;
    vec2 decoded = unpackHalf2x16(encoded);
    uint mostProbableBin = hash(uint(decoded.x));

    if(overlappingBins != 0){
        if(binIdxData.z < binIdxData.x){
            closestBin = binIdxData.z;
        }
    }

    uint binIdx = hash(closestBin);
    for(int i = 0; i < hashSize; i++){
        uint currIdx = uint(binIdx + i) % uint(hashSize);
        if(imageLoad(hashTableTexture, ivec3(coords, currIdx)).r == closestBin){
            binIdx = currIdx;
            break;
        }
    }

    // if(overlappingBins != 0){
    //     uint currIdxBest = hash(uint(binIdxData.z));
    //     for(int i = 0; i < hashSize; i++){
    //         uint currIdx = uint(currIdxBest + i) % uint(hashSize);
    //         if(imageLoad(hashTableTexture, ivec3(coords, currIdx)).r == binIdxData.z){
    //             currIdxBest = currIdx;
    //             break;
    //         }
    //     }
    //     float probZ = imageLoad(probabilityTexture, ivec3(coords, currIdxBest)).r;
    //     float probX = imageLoad(probabilityTexture, ivec3(coords, binIdx)).r;

    //     if(probZ > probX && abs(binIdxData.z - binIdxData.x) <= 1){
    //         binIdx = currIdxBest;
    //     }else if(binIdxData.z < binIdxData.x){
    //         binIdx = currIdxBest;
    //     }
    // }

    uint furthestOccupiedBinIndex = hash(uint(-binIdxData.y));
    for(int i = 0; i < hashSize; i++){
        int currIdx = int(furthestOccupiedBinIndex + i) % int(hashSize);
        if(imageLoad(hashTableTexture, ivec3(coords, currIdx)).r == furthestOccupiedBinIndex){
            furthestOccupiedBinIndex = currIdx;
            break;
        }
    }
    bool anyPoints = binIdxData.y <= 0;
    
    vec4 closestGoodColor = vec4(0.0f);
    vec4 closestGoodNormal = vec4(0.0f);
    float closestGoodDepth = 0.0f;

    vec4 furthestOccupiedColor = vec4(0.0f);
    vec4 furthestOccupiedNormal = vec4(0.0f);
    float furthestOccupiedDepth = 0.0f;

    bool found = false;
    if(binIdxData.x < 9999999 || binIdxData.z < 9999999){
        found = true;
    }

    // float probability = imageLoad(probabilityTexture, ivec3(coords, binIdx)).r + imageLoad(probabilityTexture, ivec3(coords, binIdx+1)).r;
    // closestGoodDepth = (imageLoad(depthTexture, ivec3(coords, binIdx)).r + imageLoad(depthTexture, ivec3(coords, binIdx+1)).r);
    // closestGoodColor = (imageLoad(colorTexture, ivec3(coords, binIdx)).rgba + imageLoad(colorTexture, ivec3(coords, binIdx+1)).rgba);
    // closestGoodNormal = (imageLoad(normalTexture, ivec3(coords, binIdx)).rgba + imageLoad(normalTexture, ivec3(coords, binIdx+1)).rgba);

    // if(binIdx > 0){
    //     probability += imageLoad(probabilityTexture, ivec3(coords, binIdx-1)).r;
    //     closestGoodDepth += imageLoad(depthTexture, ivec3(coords, binIdx-1)).r;
    //     closestGoodColor += imageLoad(colorTexture, ivec3(coords, binIdx-1)).rgba;
    //     closestGoodNormal += imageLoad(normalTexture, ivec3(coords, binIdx-1)).rgba;
    // }

    float probability = imageLoad(probabilityTexture, ivec3(coords, binIdx)).r;
    closestGoodDepth = imageLoad(depthTexture, ivec3(coords, binIdx)).r;
    closestGoodColor = imageLoad(colorTexture, ivec3(coords, binIdx)).rgba;
    closestGoodNormal = vec4(imageLoad(normalTexture, ivec3(coords, binIdx)).rgb, 0.0f);

    closestGoodDepth /= probability;
    closestGoodColor /= probability;
    closestGoodNormal /= probability;

    float furthestProbability = imageLoad(probabilityTexture, ivec3(coords, furthestOccupiedBinIndex)).r;
    furthestOccupiedDepth = imageLoad(depthTexture, ivec3(coords, furthestOccupiedBinIndex)).r;
    furthestOccupiedColor = imageLoad(colorTexture, ivec3(coords, furthestOccupiedBinIndex)).rgba;
    furthestOccupiedNormal = vec4(imageLoad(normalTexture, ivec3(coords, furthestOccupiedBinIndex)).rgb, 0.0f);

    furthestOccupiedDepth /= furthestProbability;
    furthestOccupiedColor /= furthestProbability;
    furthestOccupiedNormal /= furthestProbability;

    float closestProbability = imageLoad(probabilityTexture, ivec3(coords, mostProbableBin)).r;
    float closestDepth = imageLoad(depthTexture, ivec3(coords, mostProbableBin)).r / closestProbability;
    vec4 closestColor = imageLoad(colorTexture, ivec3(coords, mostProbableBin)).rgba / closestProbability;
    vec4 closestNormal = vec4(imageLoad(normalTexture, ivec3(coords, mostProbableBin)).rgb, 0.0f) / closestProbability;

    // float highestProbability = 0;
    // for(int i = 0; i < hashSize; i++){
    //     float currProbability = imageLoad(probabilityTexture, ivec3(coords, i)).r;
    //     if(currProbability > highestProbability){
    //         highestProbability = currProbability;
    //         closestDepth = imageLoad(depthTexture, ivec3(coords, i)).r / currProbability;
    //         closestColor = imageLoad(colorTexture, ivec3(coords, i)).rgba / currProbability;
    //         closestNormal = vec4(imageLoad(normalTexture, ivec3(coords, i)).rgb, 0.0f) / currProbability;
    //     }
    // }

    vec4 color = vec4(0);
    vec3 normal = vec3(0);
    float d = 0;

    if(!found && anyPoints){

        if(drawFarthest == 0){
            discard;
            return;
        }

        color = furthestOccupiedColor;
        normal = furthestOccupiedNormal.xyz;
        d = furthestOccupiedDepth;

        //color = closestColor;
        //normal = closestNormal.xyz;
        //d = closestDepth;
    }
    else if(!found){
        color = vec4(0);
        normal = vec3(0);
        d = 0;
        discard;
    }
    else{
        color = closestGoodColor;
        normal = closestGoodNormal.xyz;
        d = closestGoodDepth;
    }

    if(showNormals != 0 && colormapCurvature != 0){
        float totalProb = 0;
        int totalCount = 0;
        for(int i = 0; i < hashSize; i++){
            totalProb += imageLoad(probabilityTexture, ivec3(coords, i)).r;
            totalCount += int(imageLoad(normalTexture, ivec3(coords, i)).a);
        }
        int count = int(imageLoad(normalTexture, ivec3(coords, binIdx)).a);
        FragColor = vec4(vec3(float(count) / 100.0), 1.0);

        //FragColor = vec4(vec3(float(totalCount) / 50.0), 1.0);
    }else if(showNormals != 0){
        vec2 coords = gl_FragCoord.xy; 
        vec3 p;
        p.z = d;
        p.xy = (d*(coords - c)) / focal;
        normal = normalize(normal);
        p.z = -p.z;

        vec3 lightDir = normalize(lightPos - p);
        if(dot(normal, lightDir) < 0){
            normal = -normal;
        }
        float diff = max(dot(normal, lightDir), 0.0);
        vec3 diffuse = diff * lightColor;
        
        vec3 viewDir = normalize(-p);
        vec3 reflectDir = reflect(-lightDir, normal);
        float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32);
        vec3 specular = 0.5 * spec * lightColor;
        FragColor = clamp(vec4(spec + diffuse, 1.0), 0.0, 1.0);
        //FragColor = vec4(0.5 * (normal + 1), 1.0);
        //FragColor = vec4(normalize(-p), 1.0);
    }else if(colormapCurvature != 0){
        FragColor = color;
    }else{
        // if(isnan(d)){
        //     d = 0;
        // }
        FragColor = vec4(vec3(d), binIdx);
    }

}