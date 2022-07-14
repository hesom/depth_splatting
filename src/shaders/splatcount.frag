#version 450 core

in VertexData {
  vec3 vColor;
  vec4 vPos;
  vec3 vNormal;
  flat vec3 viewCenter;
  flat float R;
  flat vec2 vCurvature;
  flat vec3 vE1;
  flat float gradIntensity;
  flat float gradSlope;
  flat vec4 cameraPos;
}
inData;

uniform int edgeRemoval;
uniform float edgeThreshold;

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 counter;
layout(location = 2) out vec4 accDepth;
layout(location = 3) out vec4 fragNormal;

float gauss(float x /* in [0,1] */)
{
    const float pi = 3.14159265358979323846;
    const float sigma =  inData.R/4.0; // chosen so that there is almost no visible cutoff
    return exp(- x * x / (2.0 * sigma * sigma)) / (sigma * sqrt(2.0 * pi));
}

float wendland(float x, float max_val){
  // float xx = x / (inData.maxUncertainty);
  float xx = x / max_val;
  xx = min(1.0, xx);
  return pow(1.0 - xx, 4)*(4*xx + 1);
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

  float dist = length(inData.viewCenter - inData.vPos.xyz);
  float weight = wendland(dist, inData.R);
  weight = clamp(weight, 0.0, 1.0);

  FragColor = weight*vec4(inData.vColor, 1.0f);
  counter = weight*vec4(1.0f, 1.0f, 1.0f, 1.0f);
  float d = -inData.viewCenter.z;
  accDepth = weight*vec4(d, d, d, 1.0);
  fragNormal = vec4(weight*inData.vNormal, 0.0);
}