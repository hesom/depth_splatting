#version 450 core

#define NUM_LAYERS $num_layers$
in vec2 TexCoords;

uniform sampler2D colorTexture[NUM_LAYERS];
uniform sampler2D depthTexture[NUM_LAYERS];
uniform sampler2D centerTexture[NUM_LAYERS];
uniform sampler2D positionTexture[NUM_LAYERS];

out vec4 fcolor;

const float epsilon = 0.01;

float LinearizeDepth(float depth)
{
    float f = 8.0f;
    float n = 0.1f;
    return (2.0 * n) / (f + n - depth * (f - n));	
}

void main()
{
    float closestDepth = texture(depthTexture[0], TexCoords).r;
    closestDepth = LinearizeDepth(closestDepth);

    int accCounter = 0;
    vec3 accColor = vec3(0.0, .0, 0.0);
    for(int i = 0; i < NUM_LAYERS; i++)
    {
        float depth = texture(depthTexture[i], TexCoords).r;
        depth = LinearizeDepth(depth);

        if(abs(depth - closestDepth) < epsilon)
        {
            vec3 color = texture(colorTexture[i], TexCoords).rgb;
            accColor += color;
            accCounter += 1;
        }
    }

    fcolor = vec4(accColor / accCounter, 1.0);
}