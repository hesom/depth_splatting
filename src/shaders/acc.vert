#version 450 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 offset;
layout(location = 2) in vec3 normal;
layout(location = 3) in vec3 color;
layout(location = 4) in float radius;
layout(location = 5) in vec4 covariance1;
layout(location = 6) in vec4 covariance2;
layout(location = 7) in vec2 curvature;

uniform mat4 modelview;
uniform mat4 projection;

uniform int anisotropic;
uniform float scale;

smooth out vec3 vColor;
smooth out vec3 viewPos;
smooth out vec3 worldPos;
flat out vec3 viewCenter;
flat out vec3 viewNormal;
flat out uint instanceId;

const float eps = 1e-3;

const float PI = 3.1415926535897932384626433832795;
float trace(mat3 A) { return A[0][0] + A[1][1] + A[2][2]; }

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

mat3 cholesky(mat3 A) {
  mat3 L = mat3(0);
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j <= i; j++) {
      float sum = 0;
      if (j == i) {
        for (int k = 0; k < j; k++) {
          sum += pow(L[j][k], 2);
        }
        L[j][j] = sqrt(A[j][j] - sum);
      } else {
        for (int k = 0; k < j; k++) {
          sum += (L[i][k] * L[j][k]);
        }
      }
      L[i][j] = (A[i][j] - sum) / L[j][j];
    }
  }

  return L;
}

vec3 eigenvalues(mat3 A) {
  vec3 eigs = vec3(0);
  float p1 = pow(A[0][1], 2) + pow(A[0][2], 2) + pow(A[1][2], 2);
  if (p1 == 0) {
    eigs.x = A[0][0];
    eigs.y = A[1][1];
    eigs.z = A[2][2];
  } else {
    float q = trace(A) / 3;
    float p2 = pow(A[0][0] - q, 2) + pow(A[1][1] - q, 2) + pow(A[2][2] - q, 2) + 2 * p1;
    float p = sqrt(p2 / 6);

    mat3 B = (1 / p) * (A - q * mat3(1));
    float r = determinant(B) / 2;

    float phi = 0;
    if (r <= -1) {
      phi = PI / 3;
    } else if (r >= 1) {
      phi = 0;
    } else {
      phi = acos(r) / 3;
    }

    eigs.x = q + 2 * p * cos(phi);
    eigs.z = q + 2 * p * cos(phi + (2 * PI / 3));
    eigs.y = 3 * q - eigs.x - eigs.z;
  }

  return eigs;
}

mat3 extractSigma(vec4 covariance1, vec4 covariance2) {
  return mat3(covariance1.x, covariance2.x, covariance2.y, covariance2.x, covariance1.y, covariance2.z, covariance2.y,
              covariance2.z, covariance1.z);
}

float getEllipsoidProjectionWidth(mat3 A, float scale) {
  // The ellipsoid is defined as
  // x^TAx - 1 = 0

  A = inverse(A);

  mat3 L = cholesky(A);

  // x direction
  vec3 dirX = vec3(1, 0, 0);
  vec3 wX = inverse(L) * dirX;
  float sx = length(wX);

  // y direction
  vec3 dirY = vec3(0, 1, 0);
  vec3 wY = inverse(L) * dirY;
  float sy = length(wY);

  float lambda = max(sx, sy);

  // with this we do not have to calculate the inverse of A
  return (scale * lambda) / 2.0;
}

float min3(vec3 v) { return min(min(v.x, v.y), v.z); }
float max3(vec3 v) { return max(max(v.x, v.y), v.z); }

vec3 eigenvectorFromCrossProduct(mat3 A){
  vec3 v1 = A[0];
  vec3 v2 = A[1];
  vec3 v3 = A[2];

  // check linear indepdendence
  float d1 = abs(dot(normalize(v1), normalize(v2)));
  if(d1 < 1){
    return cross(v1, v2);
  }

  float d2 = abs(dot(normalize(v1), normalize(v3)));
  if(d2 < 1){
    return cross(v1, v3);
  }

  float d3 = abs(dot(normalize(v2), normalize(v3)));
  if(d3 < 1){
    return cross(v2, v3);
  }
}

float getLargestProjectedEigenvalue(mat3 A, float scale) {
  A = inverse(A);

  vec3 eigs = eigenvalues(A);
  mat3 A1 = A - eigs.x * mat3(1);
  mat3 A2 = A - eigs.y * mat3(1);
  mat3 A3 = A - eigs.z * mat3(1);

  vec3 v1 = eigenvectorFromCrossProduct(A1);
  vec3 v2 = eigenvectorFromCrossProduct(A2);
  vec3 v3 = eigenvectorFromCrossProduct(A3);

  v1 = eigs.x * normalize(v1);
  v2 = eigs.y * normalize(v2);
  v3 = eigs.z * normalize(v3);

  // project to camera plane
  vec3 n = vec3(0, 0, 1);
  vec3 w1 = v1 - dot(v1, n);
  vec3 w2 = v2 - dot(v2, n);
  vec3 w3 = v3 - dot(v3, n);

  vec3 norms;
  norms.x = length(w1);
  norms.y = length(w2);
  norms.z = length(w3);

  return scale/sqrt(max3(norms));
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

  mat3 viewRot = transpose(mat3(modelview)) * rot2;

  float R = radius;
  if (anisotropic != 0) {
    mat3 M = transpose(viewRot)*mat3(modelview)*viewRot;
    mat3 sigma = mat3(M) * extractSigma(covariance1, covariance2) * mat3(inverse(M));

    R = getEllipsoidProjectionWidth(sigma, scale);
  }

  // viewRot = mat3(rotationMatrix(axis, theta));
  viewPos = (modelview * vec4(viewRot * (R * aPos) + offset, 1.0)).xyz;
  gl_Position = projection * vec4(viewPos, 1.0);
  mat3 normalmatrix = mat3(inverse(transpose(modelview)));
  viewNormal = normalize(normalmatrix * normalize(normal));
  vColor = color;
  worldPos = rot * ((R)*aPos) + offset;
  vec3 trueVPos = (modelview * vec4(worldPos, 1.0)).xyz;
  instanceId = gl_InstanceID;

  if (dot(viewNormal, trueVPos) > 0) {
    gl_Position = vec4(100.0, 100.0, 100.0, 1.0);
  }
}