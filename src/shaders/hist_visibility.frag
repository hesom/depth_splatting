#version 450 core

smooth in vec2 TexCoords;   // not needed, probably optimized out

layout(location=0) uniform sampler2D zMinMaxTexture;
layout(location=1) uniform sampler2D histCounterTexture;
uniform layout(binding = 0, r32ui) uimage2DArray histTexture;
uniform layout(binding = 1, r32f) restrict image2DArray probabilityTexture;
uniform layout(binding = 2, rgba16f) restrict image2DArray colorTexture;
uniform layout(binding = 3, rgba16f) restrict image2DArray normalTexture;
uniform layout(binding = 4, r32f) restrict image2DArray depthTexture;

uniform int histSize;
uniform float dz;
uniform float histThreshold;
uniform int useProbability;

uniform vec3 lightPos;
uniform int showNormals;
uniform int colormapCurvature;
uniform vec2 focal;
uniform vec2 c;

const vec3 lightColor = vec3(0.5f);

layout(location=0) out vec4 FragColor;

void main() {
    ivec2 coords = ivec2(gl_FragCoord.xy);

    vec2 zMinMax = texelFetch(zMinMaxTexture, coords, 0).xy;
    float histCounter = texelFetch(histCounterTexture, coords, 0).x;

    const float zMin = -zMinMax.r;
    const float zMax = zMinMax.g;
    
    float currBinCenter = zMin - 0.5*dz;
    float closestGoodBin = currBinCenter;
    bool found = false;
    float furthestOccupiedBin = currBinCenter;
    int furthestOccupiedBinIndex = 0;

    vec4 closestGoodColor = vec4(0.0f);
    vec4 closestGoodNormal = vec4(0.0f);
    float closestGoodDepth = 0.0f;

    vec4 furthestOccupiedColor = vec4(0.0f);
    vec4 furthestOccupiedNormal = vec4(0.0f);
    float furthestOccupiedDepth = 0.0f;

    // this traverses the histogram from near fragments to far fragments
    for(int i = 0; i < histSize-1; i++){
        uint num_fragments = imageLoad(histTexture, ivec3(coords, i)).r + imageLoad(histTexture, ivec3(coords, i+1)).r;
        float probability = imageLoad(probabilityTexture, ivec3(coords, i)).r + imageLoad(probabilityTexture, ivec3(coords, i+1)).r;

        if(num_fragments > 1){
            furthestOccupiedBin = currBinCenter;
            furthestOccupiedBinIndex = i;
        }

        if(!found && (num_fragments > 1 && (probability >= histThreshold || useProbability == 0))){
            found = true;
            closestGoodBin = currBinCenter;
            closestGoodDepth = (imageLoad(depthTexture, ivec3(coords, i)).r + imageLoad(depthTexture, ivec3(coords, i+1)).r) / probability;
            closestGoodColor = (imageLoad(colorTexture, ivec3(coords, i)).rgba + imageLoad(colorTexture, ivec3(coords, i+1)).rgba) / probability;
            closestGoodNormal = (imageLoad(normalTexture, ivec3(coords, i)).rgba + imageLoad(normalTexture, ivec3(coords, i+1)).rgba) / probability;
        }
        currBinCenter += dz;
    }

    furthestOccupiedDepth = imageLoad(depthTexture, ivec3(coords, furthestOccupiedBinIndex)).r;
    furthestOccupiedColor = imageLoad(colorTexture, ivec3(coords, furthestOccupiedBinIndex)).rgba;
    furthestOccupiedNormal = imageLoad(normalTexture, ivec3(coords, furthestOccupiedBinIndex)).rgba;
    vec4 color = vec4(0);
    vec3 normal = vec3(0);
    float d = 0;
    if(!found && histCounter > 0){
        color = furthestOccupiedColor;
        normal = furthestOccupiedNormal.xyz;
        d = furthestOccupiedDepth;
    }else if(!found){
        color = vec4(-1);
        normal = vec3(-1);
        d = -1;
    }else{
        color = closestGoodColor;
        normal = closestGoodNormal.xyz;
        d = closestGoodDepth;
    }

    if(showNormals != 0){
        vec2 coords = gl_FragCoord.xy; 
        vec3 p;
        p.z = d;
        p.xy = (d*(coords - c)) / focal;
        normal = normalize(normal);

        vec3 lightDir = normalize(lightPos - p);
        if(dot(normal, lightDir) < 0){
        normal = -normal;
        }
        float diff = max(dot(normal, lightDir), 0.0);
        vec3 diffuse = diff * lightColor;
        
        vec3 viewDir = normalize(-p);
        vec3 reflectDir = reflect(-lightDir, normal);
        float spec = pow(max(dot(viewDir, reflectDir), 0.0), 32);
        vec3 specular = 0.5 * spec * lightColor;
        //FragColor = vec4((1.0 + normal) / 2.0, 1.0);
        FragColor = vec4(spec + diffuse, 1.0);
    }else if(colormapCurvature != 0){
        FragColor = color;
    }else{
        FragColor = vec4(vec3(d), 1.0);
    }

}