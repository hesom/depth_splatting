#version 450 core

smooth in vec4 vPos;

// width of bin

layout(location = 0) out vec2 zMinMax;

void main() {

    float z = -vPos.z;
    
    zMinMax = vec2(-z, z);
}