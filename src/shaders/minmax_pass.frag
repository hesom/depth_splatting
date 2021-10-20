#version 450 core

smooth in vec4 vPos;

// width of bin

layout(location = 0) out vec4 zMin;
layout(location = 1) out vec4 zMax;

void main() {

    float z = -vPos.z;
    
    zMin = vec4(vec3(z), 1.0);
    zMax = vec4(vec3(z), 1.0);
}