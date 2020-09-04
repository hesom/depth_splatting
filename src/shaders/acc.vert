#version 450 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 offset;
layout(location = 2) in vec3 normal;
layout(location = 3) in vec3 color;
layout(location = 4) in float radius;
layout(location = 5) in vec4 covariance1;
layout(location = 6) in vec4 covariance2;

uniform mat4 modelview;
uniform mat4 projection;

uniform int anisotropic;

smooth out vec3 vColor;
smooth out vec3 viewPos;
smooth out vec3 worldPos;
flat out vec3 viewCenter;
flat out vec3 viewNormal;
flat out uint instanceId;

const float eps = 1e-3;

mat4 rotationMatrix(vec3 axis, float angle) {
  axis = normalize(axis);
  float s = sin(angle);
  float c = cos(angle);
  float oc = 1.0 - c;

  return mat4(oc * axis.x * axis.x + c, oc * axis.x * axis.y - axis.z * s, oc * axis.z * axis.x + axis.y * s, 0.0,
              oc * axis.x * axis.y + axis.z * s, oc * axis.y * axis.y + c, oc * axis.y * axis.z - axis.x * s, 0.0,
              oc * axis.z * axis.x - axis.y * s, oc * axis.y * axis.z + axis.x * s, oc * axis.z * axis.z + c, 0.0, 0.0,
              0.0, 0.0, 1.0);
}

void main() {
  vec3 currOrientation = vec3(0.0, 0.0, 1.0); // straight to the front
  vec3 axis = cross(normal, currOrientation);
  float theta = acos(dot(currOrientation, normalize(normal)));

  viewCenter = (modelview * vec4(offset, 1.0)).xyz;
  vec3 viewDir = normalize(-viewCenter);
  vec3 viewAxis = cross(viewDir, currOrientation);
  float viewTheta = acos(dot(currOrientation, viewDir));


  // rotate each point such that the currOrientation and the target orientation (normal) align
  mat3 rot = mat3(rotationMatrix(axis, theta));

  mat3 rot2 = mat3(rotationMatrix(viewAxis, viewTheta));

  mat3 viewRot =transpose(mat3(modelview))* rot2;

  float R = radius;
  // if(anisotropic != 0){
  //   R = covariance2.w;
  // }

  //viewRot = mat3(rotationMatrix(axis, theta));
  viewPos = (modelview * vec4(viewRot * (R * aPos) + offset, 1.0)).xyz;
  gl_Position = projection * vec4(viewPos, 1.0);
  mat3 normalmatrix = mat3(inverse(transpose(modelview)));
  viewNormal = normalize(normalmatrix * normalize(normal));
  vColor = color;
  worldPos = rot * ((R) * aPos) + offset;
  vec3 trueVPos = (modelview * vec4(worldPos, 1.0)).xyz;
  instanceId = gl_InstanceID;

  if(dot(viewNormal, trueVPos) > 0){
    gl_Position = vec4(100.0, 100.0, 100.0, 1.0);
  }
}