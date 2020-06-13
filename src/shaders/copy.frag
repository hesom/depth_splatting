#version 450 core

out vec4 FragColor;

in vec2 TexCoords;

layout(location=0) uniform sampler2D colorTexture;

void main()
{
    FragColor = texture(colorTexture, TexCoords);
}