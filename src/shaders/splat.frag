#version 450 core

in vec3 vColor;
in vec4 vPos;
in vec3 vNormal;
flat in vec3 viewCenter;
flat in float R;

uniform int showNormals;
uniform int colormapDepth;
uniform float depthMin;
uniform float depthMax;

layout(location = 0) uniform sampler1D cmapTex;

out vec4 FragColor;

const float scale = 1.0/(depthMax - depthMin);

void main() {
  //FragColor = vec4(vColor, 1.0f);
  if(colormapDepth != 0){
    float d = -vPos.z;
    FragColor = texture(cmapTex, scale*(d - depthMin));
  }else if(showNormals != 0){
    FragColor = vec4(0.5 * (vNormal + 1), 0.0f);
  }else{
    FragColor = vec4(vec3(-vPos.z), 1.0);
  }
}