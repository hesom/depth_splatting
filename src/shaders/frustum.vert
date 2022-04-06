#version 450 core

layout(location = 0) in vec3 position;

uniform mat4 modelview;
uniform mat4 projection;

void main(){
    vec3 viewpos = (modelview * vec4(position, 1.0)).xyz;
    gl_Position = projection * vec4(viewpos, 1.0);
}