#version 450 core

smooth in vec3 viewpos;
smooth in vec3 viewNormal;

layout(location = 0) out vec4 fcolor;

uniform int showNormals;
uniform vec3 lightPos;

const vec3 lightColor = vec3(0.5f);

void main() {
  float d = -viewpos.z;

  if (showNormals != 0) {
    vec3 normal = viewNormal;
    vec3 p = viewpos;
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
    fcolor = clamp(vec4(spec + diffuse, 1.0), 0.0, 1.0);
    //fcolor = vec4(0.5 * (normal + 1), 1.0);
    //fcolor = vec4(normalize(-p), 1.0);
  }else{
    fcolor = vec4(vec3(d), 1);
  }
}