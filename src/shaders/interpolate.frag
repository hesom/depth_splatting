#version 450 core

#define NUM_LAYERS $num_layers$
in vec2 TexCoords;

uniform sampler2D colorTexture[NUM_LAYERS];
uniform sampler2D normalTexture[NUM_LAYERS];
uniform sampler2D centerTexture[NUM_LAYERS];
uniform sampler2D positionTexture[NUM_LAYERS];

out vec4 fcolor;

const float epsilon = 100;

float near = 0.01;
float far = 8.0;

// Matrix with hermite coefficients
const mat4 H = mat4(
    vec4(1, 0, 0, 0),
    vec4(0, 0, 1, 0),
    vec4(-3, 3, -2, -1),
    vec4(2, -2, 1, 1)
);
const mat4 HT = transpose(H);

// constants for mixed partial derivatives, just for clarity in the formulas
const float fxy00 = 0;
const float fxy11 = 0;
const float fxy01 = 0;
const float fxy10 = 0;

float LinearizeDepth(float depth) 
{
    float z = depth * 2.0 - 1.0; // back to NDC 
    return (2.0 * near * far) / (far + near - z * (far - near));	
}

vec3 normalvis(vec3 normal)
{
    return 0.5*normal + 0.5;
}

// "half" hermetic basis functions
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

// "full" hermetic basis functions
float h00(float t)
{
    return 2*t*t*t - 3*t*t + 1;
}

float h10(float t)
{
    return t*t*t - 2*t*t + t;
}

float h01(float t)
{
    return -2*t*t*t + 3*t*t;
}

float h11(float t)
{
    return t*t*t - t*t;
}

void main()
{
    vec3 center0 = texture(centerTexture[0], TexCoords).xyz;
    vec3 position0 = texture(positionTexture[0], TexCoords).xyz;
    float z0 = -position0.z;
    vec3 normal0 = texture(normalTexture[0], TexCoords).xyz;
    vec2 m0 = normal0.xy / normal0.z;

    float d = 0;
    float dTest = 0;
    vec2 pos;
    float normalTestz;
    for(int i = NUM_LAYERS-1; i < NUM_LAYERS; i++)
    {
        // interpolate p0 = z(center0) and p1 = z(centeri) with known slopes m0 and m1
        // we are at position position.xy - centeri.xy/|center0 - centeri|
        vec3 center1 = texture(centerTexture[i], TexCoords).xyz;
        vec3 position1 = texture(positionTexture[i], TexCoords).xyz;
        vec3 normal1 = texture(normalTexture[i], TexCoords).xyz;
        float z1 = -position1.z;

        if(z0 == 0)
        {
            d = z1;
            continue;
        }
        if(z1 == 0)
        {
            d = z0;
            continue;
        }

        if(abs(z1- z0) > epsilon)
        {
            pos = vec2(0);
            d = z0;
            continue;
        }

        if(center0.x > center1.x)
        {
            float reflection = 2*abs(center0.x-center1.x);
            center1.x += reflection;
            position1.x += reflection;
            normal1.x = -normal1.x;
        }

        if(center0.y > center1.y)
        {
            float reflection = 2*abs(center0.y-center1.y);
            center1.y += reflection;
            position1.y += reflection;
            normal1.y = -normal1.y;
        }

        normalTestz = normal1.z;
       
        pos = vec2(position1.xy - center0.xy) / (center1.xy - center0.xy);

        if(any(lessThan(pos, vec2(0))))
        {
            d = z0;
            pos = vec2(0.0, 0.0);
            continue;
        }
        if(any(greaterThan(pos, vec2(1))))
        {
            d = z1;
            pos = vec2(0.0, 0.0);
            continue;
        }

        vec2 m1 = normal1.xy / normal1.z;
        float deltaX = abs(center0.x - center1.x);
        float deltaY = abs(center0.y - center1.y);
        
        // scale slopes
        float fx00 = deltaX * m0.x;
        float fx11 = deltaX * m1.x;
        float fx01 = deltaX * 0.5 * (m0.x + m1.x);
        float fx10 = deltaX * 0.5 * (m0.x + m1.x);
        
        float fy00 = deltaY * m0.y;
        float fy11 = deltaY * m1.y;
        float fy01 = deltaY * 0.5 * (m0.y + m1.y);
        float fy10 = deltaY * 0.5 * (m0.y + m1.y);

        // set points
        float f00 = z0;
        float f11 = z1;
        
        // taylor expand missing points
        float f01 = clamp(0.5 * (f00 + fy00 + f11 - fx11), min(f00, f11), max(f00, f11));
        float f10 = clamp(0.5 * (f00 + fx11 + f11 - fy11), min(f00, f11), max(f00, f11));

        // built coefficient matrix
        const mat4 F = mat4(
            f00, f10, fx00, fx10,       // column1
            f01, f11, fx01, fx11,       // column2
            fy00, fy10, fxy00, fxy10,   // column3
            fy01, fy11, fxy01, fxy11    // column4
        );

        // compute local surface
        const mat4 A = HT * F * H;

        // evaluate surface at current position
        vec2 pos2 = pos*pos;
        vec2 pos3 = pos2*pos;

        vec4 X = vec4(1, pos.x, pos2.x, pos3.x);
        vec4 Y = vec4(1, pos.y, pos2.y, pos3.y);

        d = dot(X, A * Y);
        dTest = z1;
    }
    
    dTest = -texture(positionTexture[NUM_LAYERS-1], TexCoords).z;
    fcolor = vec4(normal0, 1.0);
    fcolor = vec4(d,d,d,1.0);
    float diff = min(abs(d-z0), abs(d-dTest));
    fcolor = vec4(diff,z0, dTest, d);
    //fcolor = vec4(vec3(pos, 0), 1.0);
    //fcolor = vec4(normal0.z, 0, 0, 1.0);
}