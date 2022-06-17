#version 450 core

in vec3 vColor;
in vec4 vPos;
flat in vec3 vCenter;
flat in float vGradIntensity;
flat in float R;

uniform int edgeRemoval;
uniform float edgeThreshold;

out vec4 FragColor;

void main() {
  if(length(vCenter - vPos.xyz) > R){
    discard;
    return;
  }
  if(edgeRemoval != 0 && vGradIntensity > edgeThreshold){
    discard;
    return;
  }

  FragColor = vec4(vColor, 1.0f);
}