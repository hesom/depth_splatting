#version 450 core

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;

uniform mat4 modelview;
uniform mat4 projection;

smooth out vec3 viewpos;
smooth out vec3 viewNormal;

void main(){
    viewpos = (modelview * vec4(position, 1.0)).xyz;
    gl_Position = projection * vec4(viewpos, 1.0);
    viewNormal = (transpose(inverse(modelview)) * vec4(normal, 0.0)).xyz;
}