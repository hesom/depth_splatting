#version 450 core

#define NUM_LAYERS $num_layers$
in vec2 TexCoords;

uniform sampler2D colorTexture[NUM_LAYERS];
uniform sampler2D depthTexture[NUM_LAYERS];
uniform sampler2D centerTexture[NUM_LAYERS];
uniform sampler2D positionTexture[NUM_LAYERS];

out vec4 fcolor;

void main()
{
    vec4 color = texture(colorTexture[3], TexCoords);

    fcolor = color;
}