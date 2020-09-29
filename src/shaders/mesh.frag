#version 450 core

smooth in vec3 viewpos;
smooth in vec3 viewNormal;

layout(location = 0) out vec4 fcolor;

uniform int showNormals;

void main() {
  float d = -viewpos.z;

  if (showNormals != 0) {
    fcolor = vec4(0.5 * (viewNormal + 1), 0.0f);
  }else{
    fcolor = vec4(vec3(d), 1);
  }
}