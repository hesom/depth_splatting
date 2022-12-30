#version 450 core

out vec4 FragColor;

in vec2 TexCoords;

layout(location = 0) uniform sampler2D colorAccTexture;
layout(location = 1) uniform sampler2D depthAccTexture;
layout(location = 2) uniform sampler2D counterTexture;
layout(location = 3) uniform sampler2D normalTexture;

uniform vec3 lightPos;
uniform int showNormals;
uniform int colormapCurvature;
uniform vec2 focal;
uniform vec2 c;
uniform int outlierRemoval;
uniform float threshold;

const vec3 lightColor = vec3(0.5f);

float LinearizeDepth(vec2 uv) {
  float far = 8.0f;
  float near = 0.01f;
  float z = texture(depthAccTexture, uv).x;
  float counter = texture(counterTexture, TexCoords).r;
  z /= counter;
  //z = z * 2.0 - 1.0; // back to NDC
  return z;
}

void main() {
  vec4 color = texture(colorAccTexture, TexCoords);
  float counter = texture(counterTexture, TexCoords).r;
  if(outlierRemoval != 0 && counter < threshold){
    discard;
    return;
  }
  float counter_rgb = texture(counterTexture, TexCoords).g;
  float d = texture(depthAccTexture, TexCoords).r;
  color /= counter_rgb;
  d = LinearizeDepth(TexCoords);
  if (isinf(d) || isnan(d)) {
    d = 0;
  }



  FragColor = color;
  // uncomment to per-pixel visualize overdraw
  // FragColor = vec4(counter / 20);
  gl_FragDepth = d;
  if (showNormals != 0) {
    vec3 normal = texture(normalTexture, TexCoords).xyz;
    vec2 coords = gl_FragCoord.xy; 
    vec3 p;
    p.z = d;
    p.xy = (d*(coords - c)) / focal;
    p.z = -p.z;
    normal /= counter;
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

    vec3 ambient = vec3(0.2);
    //FragColor = vec4((1.0 + normal) / 2.0, 1.0);
    FragColor = clamp(vec4(spec + diffuse, 1.0), 0.0, 1.0);
  } else if(colormapCurvature != 0){
    FragColor = color;
  }else{
    FragColor = vec4(vec3(d), 1.0);
  }
}