#version 450 core

in vec3 vColor;
in vec4 vPos;
flat in vec3 viewCenter;
flat in float R;

out vec4 FragColor;

void main() {
  //FragColor = vec4(vColor, 1.0f);
  FragColor = vec4(vec3(-vPos.z), 1.0);
}