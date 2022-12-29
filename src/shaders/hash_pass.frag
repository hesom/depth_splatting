#version 450 core

#extension GL_NV_shader_atomic_float : require
#extension GL_NV_shader_atomic_fp16_vector : require
#extension GL_NV_gpu_shader5: require
#extension GL_ARB_fragment_shader_interlock: require

layout(pixel_interlock_unordered) in;

in VertexData {
  vec3 vColor;
  vec4 vPos;
  vec3 vNormal;
  flat vec3 viewCenter;
  flat float R;
  flat vec2 vCurvature;
  flat vec3 vE1;
  flat mat3 sigma;
  flat float gradIntensity;
  flat float gradSlope;
  flat float minUncertainty;
  flat float maxUncertainty;
  flat vec4 cameraPos;
}
inData;

layout(location = 0) uniform sampler2D zMinMaxTexture;
uniform layout(binding = 0, r32f) restrict image2DArray probabilityTexture;
uniform layout(binding = 1, rgba16f) restrict image2DArray colorTexture;
uniform layout(binding = 2, rgba16f) restrict image2DArray normalTexture;
uniform layout(binding = 3, r32f) restrict image2DArray depthTexture;
uniform layout(binding = 4, r32ui) restrict uimage2DArray hashTableTexture;
uniform layout(binding = 5, r32ui) restrict uimage2D encodeTexture;

uniform uint hashBits;
uniform float dz;
uniform float histThreshold;
uniform int useProbability;
uniform int overlappingBins;
uniform int useZmin;

layout(location = 0) out vec3 color;

float gauss(float x /* in [0,1] */)
{
    const float pi = 3.14159265358979323846;
    const float sigma =  inData.R/4.0; // chosen so that there is almost no visible cutoff
    return exp(- x * x / (2.0 * sigma * sigma)) / (sigma * sqrt(2.0 * pi));
}

uint hash(uint z){
  uint p = 2654435769;
  return (z*p) >> (32 - hashBits);
}

float wendland(float x, float max_val){
  // float xx = x / (inData.maxUncertainty);
  float xx = x / max_val;
  xx = min(1.0, xx);
  return pow(1.0 - xx, 4)*(4*xx + 1);
}

float mahal(vec3 x, mat3 sigma)
{
  return sqrt(dot(x, sigma * x));
}

const uint hashSize = uint(pow(2, hashBits));
const uint emptyCell = hashSize;  // convention

void main() {
    if(length(inData.vPos.xyz - inData.viewCenter) > inData.R){
      discard;
      return;
    }
    ivec2 coords = ivec2(gl_FragCoord.xy);

    vec2 zMinMax = texelFetch(zMinMaxTexture, coords, 0).xy;
    float zMin = -zMinMax.x;
    float zMax = zMinMax.y;

    float z = length(inData.vPos.xyz);
    // compute correct bin
    int z_binned = 0;
    float bin_border = 0.0;
    bool is_in_first_half = false;

    if(useZmin != 0){
      z_binned = int((z - zMin) / dz);
    }else{
      z_binned = int(z / dz);
    }

    uint binIdx = hash(z_binned);

    float dist = length(inData.viewCenter - inData.vPos.xyz);
    float weight = wendland(dist, inData.R);
    weight = clamp(weight, 0.0, 1.0);
    // set weight to 0 if it is smaller than 16 bit float minimum
    if(weight < 1.0/65536.0){
      weight = 1.0/65536.0;
    }

    vec4 fragColor = weight * vec4(inData.vColor, 1.0f);
    vec4 fragNormal = vec4(weight * inData.vNormal, 1.0f);  // last component is counter
    float d = -weight*inData.viewCenter.z;

    if(overlappingBins != 0){

      int shifted_z_binned = int(((z -0.5*dz) - (useZmin != 0 ? zMin : 0)) / dz);
      int global_z_binned1 = z_binned*2;
      int global_z_binned2 = shifted_z_binned*2 + 1;
      uint binIdx = hash(global_z_binned1);
      float prevProbability = 0.0f;
      float prevBinProbability = 0.0f;
      for(int i = 0; i < hashSize; i++){
        uint currIdx = int(binIdx + i) % uint(hashSize);
        uint prev = imageAtomicCompSwap(hashTableTexture, ivec3(coords, currIdx), emptyCell, global_z_binned1);
        // prev is 0 if the cell is empty, z_binned if it is occupied by values of the same surface and something else if it is a new surface, i.e. a collision
        // nothing else is to be done in that case for this fragment
        if(prev == emptyCell || prev == global_z_binned1){
          prevProbability = imageAtomicAdd(probabilityTexture, ivec3(coords, currIdx), weight);
          imageAtomicAdd(colorTexture, ivec3(coords, currIdx), f16vec4(fragColor));
          imageAtomicAdd(normalTexture, ivec3(coords, currIdx), f16vec4(fragNormal));
          imageAtomicAdd(depthTexture, ivec3(coords, currIdx), d);

          break;
        }
      }

      if(global_z_binned2 != 0){
        uint prevBinIndex = hash(global_z_binned2);
        for(int i = 0; i < hashSize; i++){
          uint currIdx = int(prevBinIndex + i) % uint(hashSize);
          uint prev = imageAtomicCompSwap(hashTableTexture, ivec3(coords, currIdx), emptyCell, global_z_binned2);
          if(prev == emptyCell || prev == global_z_binned2){
            prevBinProbability = imageAtomicAdd(probabilityTexture, ivec3(coords, currIdx), weight);
            imageAtomicAdd(colorTexture, ivec3(coords, currIdx), f16vec4(fragColor));
            imageAtomicAdd(normalTexture, ivec3(coords, currIdx), f16vec4(fragNormal));
            imageAtomicAdd(depthTexture, ivec3(coords, currIdx), d);

            break;
          }
        }
      }

      color = vec3(9999999.0, -global_z_binned2, 9999999.0);

      if(weight > 0 && (((prevProbability+weight) >= histThreshold))){
        color.x = global_z_binned1;
      }
      if(global_z_binned2 != 0 && weight > 0 && (((prevBinProbability+weight) >= histThreshold))){
        color.z = global_z_binned2;
      }
      
    }else{
      for(int i = 0; i < hashSize; i++){
        uint currIdx = int(binIdx + i) % uint(hashSize);
        uint prev = imageAtomicCompSwap(hashTableTexture, ivec3(coords, currIdx), emptyCell, z_binned);
        // prev is 0 if the cell is empty, z_binned if it is occupied by values of the same surface and something else if it is a new surface, i.e. a collision
        // nothing else is to be done in that case for this fragment
        if(prev == emptyCell || prev == z_binned){
          float prevProbability = imageAtomicAdd(probabilityTexture, ivec3(coords, currIdx), weight);
          imageAtomicAdd(colorTexture, ivec3(coords, currIdx), f16vec4(fragColor));
          imageAtomicAdd(normalTexture, ivec3(coords, currIdx), f16vec4(fragNormal));
          imageAtomicAdd(depthTexture, ivec3(coords, currIdx), d);

          uint encoded = packHalf2x16(vec2(z_binned, prevProbability + weight));
          imageAtomicMax(encodeTexture, coords, encoded);

          if((((prevProbability+weight) >= histThreshold))){
            color = vec3(z_binned, -z_binned, 9999999.0); // first component: closest good bin, second component max bin with stuff inside, third component: marker
          }else{
            color = vec3(9999999.0, -z_binned, 9999999.0); // max float value
          }
          break;
        }
      }
    }
    // This point can only be reached if no empty or fitting bin could be found
}