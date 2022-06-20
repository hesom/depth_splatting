#version 450 core

smooth in vec4 vPos;
flat in vec3 vCenter;
flat in float R;

// width of bin

layout(location = 0) out vec2 zMinMax;

void main() {
    if(length(vPos.xyz - vCenter) > R){
        discard;
    }
    float z = length(vPos.xyz);
    
    zMinMax = vec2(-z, z);
}