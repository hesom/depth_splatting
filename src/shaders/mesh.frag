#version 450 core

smooth in vec3 viewpos;

layout(location = 0) out vec4 fcolor;

void main(){
    float d = -viewpos.z;

    fcolor = vec4(vec3(d / 5), 1);
}