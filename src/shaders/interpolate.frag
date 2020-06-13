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

float h1(float x, float w)
{
    if(w == 0)
    {
        return 0;
    }

    return (-1/(w*w))*x*x - 1;
}

float h2(float x, float w)
{
    if(w == 0)
    {
        return 0;
    }

    return (-1/w)*x*x + x;
}

float h3(float x, float w)
{
    if(w == 0)
    {
        return 1;
    }
    
    return (x*x)/(w*w);
}

void main()
{
    vec3 accColor = texture(colorTexture[0], TexCoords).rgb;
    vec3 firstCenter = texture(centerTexture[0], TexCoords).xyz;
    vec3 firstPosition = texture(positionTexture[0], TexCoords).xyz;
    float w_d = distance(firstCenter, firstPosition);
    float closestDepth = -firstPosition.z;
    float z_d = closestDepth;

    for(int i = 1; i < NUM_LAYERS; i++)
    {
        vec3 position = texture(positionTexture[i], TexCoords).xyz;
        float z_s = -position.z;
        if(abs(z_s - closestDepth) < epsilon)
        {
            vec3 color = texture(colorTexture[i], TexCoords).rgb;
            vec3 center = texture(centerTexture[i], TexCoords).xyz;
            vec3 position = texture(positionTexture[i], TexCoords).xyz;
            w_d = distance(firstCenter, center);
            float w_s = distance(center, position);
            float z_c = -center.z;

            // depth
            float term1 = z_c * h1(w_s, w_d);
            float term2 = ((z_s - z_c)/w_s) * h2(w_s, w_d);
            float term3 = z_d * h3(w_s, w_d);
            z_d = term1 + term2 + term3;

            // color
            vec3 colorTerm1 = color * h1(w_s, w_d);
            // term2 is 0 because color is constant over splat
            vec3 colorTerm3 = accColor * h3(w_s, w_d);
            accColor = colorTerm1 + colorTerm3;

            w_d = min(w_s, w_d);
        }
    }

    fcolor = vec4(z_d, z_d, z_d, 1.0);
    //fcolor = vec4(closestDepth,closestDepth,closestDepth, 1.0);
}

