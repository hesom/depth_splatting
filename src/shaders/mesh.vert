#version 450 core

layout(location = 0) in vec3 position;

uniform mat4 modelview;
uniform mat4 projection;

smooth out vec3 viewpos;

void main(){
    viewpos = (modelview * vec4(position, 1.0)).xyz;
    gl_Position = projection * vec4(viewpos, 1.0);
}