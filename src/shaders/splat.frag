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

uniform int showNormals;
uniform int colormapCurvature;
uniform float curvatureMin;
uniform float curvatureMax;
uniform int edgeRemoval;
uniform float edgeThreshold;

uniform vec3 lightPos;

const vec3 lightColor = vec3(0.5f);

layout(location = 0) uniform sampler1D cmapTex;

out vec4 FragColor;

const float scale = 1.0/(curvatureMax - curvatureMin);

void main() {

  if(length(inData.vPos.xyz - inData.viewCenter) > inData.R){
    discard;
    return;
  }

  if(edgeRemoval != 0 && inData.gradIntensity > edgeThreshold){
    discard;
    return;
  }
  //FragColor = vec4(vColor, 1.0f);
  if(inData.R == 0){
    FragColor = vec4(inData.vColor, 1.0);
    return;
  }

  if(colormapCurvature != 0){
    // float d = abs(0.5*(inData.vCurvature.x + inData.vCurvature.y));
    // float d = abs(inData.gradIntensity);
    // FragColor = texture(cmapTex, scale*(d - curvatureMin));
    vec3 normal = normalize(inData.vNormal.xyz);
    vec3 lightDir = normalize(lightPos - inData.vPos.xyz);
    if(dot(normal, lightDir) < 0 ){
      normal = -normal;
    }
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = diff * inData.vColor.xyz;

    vec3 viewDir = normalize(-inData.vPos.xyz);
    vec3 reflectDir = reflect(-lightDir, normal);
    float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32);
    vec3 specular = 0.5 * spec * lightColor;

    FragColor = vec4(inData.vColor.xyz, 1.0);
  }else if(showNormals != 0){
    FragColor = vec4(0.5 * (inData.vNormal + 1), 0.0f);
  }else{
    FragColor = vec4(vec3(-inData.vPos.z), 1.0);
  }
}