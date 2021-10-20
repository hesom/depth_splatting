#version 450 core

in vec3 vColor;
in vec4 vPos;
flat in float vGradIntensity;
flat in float vGradSlope;

uniform int edgeRemoval;
uniform float edgeThreshold;

out vec4 FragColor;

void main() {
  if(edgeRemoval != 0 && vGradIntensity > edgeThreshold){
    discard;
    return;
  }

  FragColor = vec4(vColor, 1.0f);
}