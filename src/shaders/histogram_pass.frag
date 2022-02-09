#version 450 core

#extension GL_NV_shader_atomic_float : require
#extension GL_NV_shader_atomic_fp16_vector : require
#extension GL_NV_gpu_shader5: require
#extension GL_ARB_fragment_shader_interlock : require

// layout(pixel_interlock_unordered) in;
smooth in vec4 vPos;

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
uniform layout(binding = 0, r32ui) restrict uimage2DArray histTexture;
uniform layout(binding = 1, r32f) restrict image2DArray probabilityTexture;
uniform layout(binding = 2, rgba16f) restrict image2DArray colorTexture;
uniform layout(binding = 3, rgba16f) restrict image2DArray normalTexture;
uniform layout(binding = 4, r32f) restrict image2DArray depthTexture;

uniform int numArrayLayers;
uniform float dz;
uniform float histThreshold;
uniform int useProbability;

layout(location = 0) out vec3 color;

float gauss(float x /* in [0,1] */)
{
    const float pi = 3.14159265358979323846;
    const float sigma =  1.0/(4.0*inData.R); // chosen so that there is almost no visible cutoff
    return exp(- x * x / (2.0 * sigma * sigma)) / (sigma * sqrt(2.0 * pi));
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

void main() {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    vec2 zMinMax = texelFetch(zMinMaxTexture, coords, 0).xy;
    float zMin = -zMinMax.x;
    float zMax = zMinMax.y;
    // float dz = (zMax - zMin) / float(numArrayLayers);

    float z = -inData.vPos.z;
    // compute correct bin
    int binIdx = int(clamp((z - zMin) / dz, 0, numArrayLayers));

    vec3 dir = normalize(inData.vPos.xyz);
    vec3 V = vec3(dir.x, dir.y, 0.0);
    V = vec3(0);
    vec3 P = inData.viewCenter;
    mat3 sigma = inData.sigma;
    float s = -(dot(V - P, sigma*dir) / (dot(dir, sigma*dir)));
    vec3 P_s = V + s*dir;

    vec3 s_dir = normalize(inData.viewCenter - P_s);
    float max_val = mahal(s_dir, sigma);
    float dist = mahal(inData.viewCenter- P_s, sigma);
    float weight = wendland(dist, max_val * max_val);
    clamp(weight, 0.0, 1.0);

    vec4 fragColor = weight * vec4(inData.vColor, 1.0f);
    vec4 fragNormal = weight * vec4(inData.vNormal, 0.0f);
    float d = -weight * P_s.z;

    // beginInvocationInterlockARB();
    uint prevCount = imageAtomicAdd(histTexture, ivec3(coords, binIdx), 1);
    float prevProbability = imageAtomicAdd(probabilityTexture, ivec3(coords, binIdx), weight);
    // uint prevCount2 = imageAtomicAdd(histTexture, ivec3(coords, binIdx+1), 1);
    // float prevProbability2 = imageAtomicAdd(probabilityTexture, ivec3(coords, binIdx+1), weight);

    imageAtomicAdd(colorTexture, ivec3(coords, binIdx), f16vec4(fragColor));
    imageAtomicAdd(normalTexture, ivec3(coords, binIdx), f16vec4(fragNormal));
    // imageAtomicAdd(colorTexture, ivec3(coords, binIdx+1), f16vec4(fragColor));
    // imageAtomicAdd(normalTexture, ivec3(coords, binIdx+1), f16vec4(fragNormal));

    imageAtomicAdd(depthTexture, ivec3(coords, binIdx), d);
    // imageAtomicAdd(depthTexture, ivec3(coords, binIdx+1), d);

    if(weight > 0 && prevCount > 1 && (((prevProbability+weight) >= histThreshold) || useProbability == 0)){
      color = vec3(binIdx, -binIdx, -1.0); // first component: closest good bin, second component max bin with stuff inside, third component: marker
    }
    // else if(weight > 0 && prevCount2 > 0  && (((prevProbability2+weight) >= 1.5*histThreshold) || useProbability == 0)){
    //   color = vec3(binIdx+1, -(binIdx+1), -1.0);
    // }
    else{
      color = vec3(9999999.0, -binIdx, -1.0); // max float value
    }
    // endInvocationInterlockARB();
}