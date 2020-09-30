#version 450 core

in vec3 vColor;
in vec4 vPos;
in vec3 vNormal;
flat in vec3 viewCenter;
flat in float R;
flat in vec2 vCurvature;

uniform int showNormals;
uniform int colormapCurvature;
uniform float curvatureMin;
uniform float curvatureMax;

layout(location = 0) uniform sampler1D cmapTex;

out vec4 FragColor;

const float scale = 1.0/(curvatureMax - curvatureMin);

void main() {
  //FragColor = vec4(vColor, 1.0f);
  if(colormapCurvature != 0){
    float d = abs(0.5*(vCurvature.x + vCurvature.y));
    FragColor = texture(cmapTex, scale*(d - curvatureMin));
  }else if(showNormals != 0){
    FragColor = vec4(0.5 * (vNormal + 1), 0.0f);
  }else{
    FragColor = vec4(vec3(-vPos.z), 1.0);
  }
}