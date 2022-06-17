#version 450 core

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

layout(location = 0) uniform sampler2D histInfoTexture;

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 counter;
layout(location = 2) out vec4 accDepth;
layout(location = 3) out vec4 fragNormal;

uniform int edgeRemoval;
uniform float edgeThreshold;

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
    if(length(inData.vPos.xyz - inData.viewCenter) > inData.R){
      discard;
      return;
    }
    if(edgeRemoval != 0 && inData.gradIntensity > edgeThreshold){
        discard;
        return;
    }

    ivec2 coords = ivec2(gl_FragCoord.xy);
    vec4 binInfo = texelFetch(histInfoTexture, coords, 0);
    float bestBin = binInfo.x;
    float zMin = binInfo.y;
    float zMax = binInfo.z;
    float dz = binInfo.w;

    float z = -inData.vPos.z;

    if(all(equal(binInfo, vec4(-1.0)))){
      discard;
      return;
    }

    if(abs(z - bestBin) > 2*dz){
        discard;
        return;
    }

    vec3 dir = normalize(inData.vPos.xyz);
    vec3 V = vec3(dir.x, dir.y, 0.0);
    V = vec3(0);
    vec3 P = inData.viewCenter;
    mat3 sigma = inData.sigma;

    //sigma = inverse(sigma);

    float s = -(dot(V - P, sigma*dir) / (dot(dir, sigma*dir)));

    vec3 P_s = V + s*dir;

    vec3 s_dir = normalize(inData.viewCenter - P_s);

    float max_val = mahal(s_dir, sigma);
    float dist = mahal(inData.viewCenter- P_s, sigma);
    float weight = wendland(dist, max_val * max_val);
    clamp(weight, 0.0, 1.0);

    FragColor = weight*vec4(inData.vColor, 1.0f);
    counter = weight * vec4(1.0f, 1.0f, 1.0f, 1.0f);
    float d = -P_s.z;
    accDepth = weight*vec4(d, d, d, 1.0);
    fragNormal = vec4(weight*inData.vNormal, 0.0);
}