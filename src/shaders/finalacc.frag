#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

uniform layout(location = 0) sampler2D positionTexture;
uniform layout(location = 1) sampler2D viewposTexture;

uniform int viewportWidth;
uniform int viewportHeight;

uniform int iterationVis;

uniform mat4 modelview;

struct Point {
  vec4 position;
  vec4 normal;
  vec4 covariance1;
  vec4 covariance2;
  vec4 color;
  float confidence;
  float radius;
};

uint idBuffer[128];

layout(std430, binding = 0) restrict readonly buffer shader_data { Point points[]; };

out vec4 fcolor;

// constants for globalized newton method
const float alpha1 = 1e-4;
const float alpha2 = 0.9;
const int p = 4;
const float beta = 0.5;
const float gamma = 1e-4;

const float PI = 3.1415926535897932384626433832795;

float trace(mat3 A) { return A[0][0] + A[1][1] + A[2][2]; }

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

float min3(vec3 v) { return min(min(v.x, v.y), v.z); }
float max3(vec3 v) { return max(max(v.x, v.y), v.z); }

void Hessian_and_grad(out mat3 H, out vec3 G, vec3 p, mat3 Sigma, float theta, float phi, float d) {

  float sinTheta = sin(theta);
  float sinPhi = sin(phi);
  float cosTheta = cos(theta);
  float cosPhi = cos(phi);

  vec3 n = vec3(sinTheta * cosPhi, sinPhi * sinTheta, cosTheta);
  float nTp = dot(n, p);
  float nTp2n = -2 * nTp;
  vec3 nSigma = Sigma * n;
  float nTSigman = dot(n, nSigma);
  float nSigma1_2n = -2 * nSigma.x;
  float nSigma2_2n = -2 * nSigma.y;
  float nSigma3_2n = -2 * nSigma.z;
  float nsigma1_4n = -4 * nSigma.x;
  float nsigma2_4n = -4 * nSigma.y;
  float nsigma3_4n = -4 * nSigma.z;
  float p_x = p.x;
  float p_y = p.y;
  float p_z = p.z;
  float n_x = n.x;
  float n_y = n.y;
  float n_z = n.z;
  float s_11 = Sigma[0][0];
  float s_12 = Sigma[0][1];
  float s_13 = Sigma[0][2];
  float s_22 = Sigma[1][1];
  float s_23 = Sigma[1][2];
  float s_33 = Sigma[2][2];

  H[0][0] = nTp2n * (-d + nTp) / nTSigman +
            (cosPhi * n_z * p_x + n_z * p_y * sinPhi - p_z * sinTheta) *
                (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) / nTSigman +
            pow(-d + nTp, 2) *
                (2 * cosPhi * n_z * (-cosPhi * n_z * s_11 - n_z * s_12 * sinPhi + s_13 * sinTheta) -
                 n_x * (-n_x * s_11 - n_y * s_12 - n_z * s_13) + n_x * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_y * (-n_x * s_12 - n_y * s_22 - n_z * s_23) + n_y * (n_x * s_12 + n_y * s_22 + n_z * s_23) +
                 2 * n_z * sinPhi * (-cosPhi * n_z * s_12 - n_z * s_22 * sinPhi + s_23 * sinTheta) +
                 2 * n_z * (n_x * s_13 + n_y * s_23 + n_z * s_33) -
                 sinTheta * (-cosPhi * n_z * s_13 - n_z * s_23 * sinPhi + s_33 * sinTheta) +
                 sinTheta * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta)) /
                pow(nTSigman, 2) +
            2 * (-d + nTp) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) *
                (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
                pow(nTSigman, 2) +
            pow(-d + nTp, 2) *
                (-2 * cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 2 * n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 2 * n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 2 * n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 2 * n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 2 * sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) *
                (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
                pow(nTSigman, 3);
  H[0][1] =
      (-d + nTp) * (2 * cosPhi * n_z * p_y - 2 * n_z * p_x * sinPhi) / nTSigman +
      (n_x * p_y - n_y * p_x) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) / nTSigman +
      pow(-d + nTp, 2) *
          (cosPhi * n_z * (-n_x * s_12 + n_y * s_11) + cosPhi * n_z * (-n_x * s_12 - n_y * s_22 - n_z * s_23) +
           n_x * (-cosPhi * n_z * s_12 + n_z * s_11 * sinPhi) +
           n_x * (-cosPhi * n_z * s_12 - n_z * s_22 * sinPhi + s_23 * sinTheta) +
           n_y * (-cosPhi * n_z * s_22 + n_z * s_12 * sinPhi) -
           n_y * (-cosPhi * n_z * s_11 - n_z * s_12 * sinPhi + s_13 * sinTheta) +
           n_z * sinPhi * (-n_x * s_22 + n_y * s_12) - n_z * sinPhi * (-n_x * s_11 - n_y * s_12 - n_z * s_13) +
           n_z * (-cosPhi * n_z * s_23 + n_z * s_13 * sinPhi) + sinTheta * (n_x * s_23 - n_y * s_13)) /
          pow(nTSigman, 2) +
      (-d + nTp) * (2 * n_x * p_y - 2 * n_y * p_x) *
          (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
           n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
           n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
           sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
          pow(nTSigman, 2) +
      (-d + nTp) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) *
          (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           n_z * (n_x * s_23 - n_y * s_13)) /
          pow(nTSigman, 2) +
      pow(-d + nTp, 2) *
          (-2 * n_x * (n_x * s_12 - n_y * s_11) - 2 * n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           2 * n_y * (n_x * s_22 - n_y * s_12) + 2 * n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           2 * n_z * (n_x * s_23 - n_y * s_13)) *
          (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
           n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
           n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
           n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
           n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
           sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
          pow(nTSigman, 3);
  H[0][2] = (-2 * cosPhi * n_z * p_x - 2 * n_z * p_y * sinPhi + 2 * p_z * sinTheta) / nTSigman +
            (2 * d + nTp2n) *
                (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
                 n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
                 n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
                 sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
                pow(nTSigman, 2);
  H[1][0] = H[0][1];
  H[1][1] = (-d + nTp) * (-2 * n_x * p_x - 2 * n_y * p_y) / nTSigman +
            (n_x * p_y - n_y * p_x) * (2 * n_x * p_y - 2 * n_y * p_x) / nTSigman +
            pow(-d + nTp, 2) *
                (n_x * (n_x * s_11 + n_y * s_12) + 2 * n_x * (-n_x * s_22 + n_y * s_12) +
                 n_x * (n_x * s_11 + n_y * s_12 + n_z * s_13) - n_y * (-n_x * s_12 + n_y * s_11) +
                 n_y * (n_x * s_12 - n_y * s_11) + n_y * (n_x * s_12 + n_y * s_22) -
                 n_y * (-n_x * s_12 - n_y * s_22 - n_z * s_23) + n_z * (n_x * s_13 + n_y * s_23)) /
                pow(nTSigman, 2) +
            2 * (-d + nTp) * (2 * n_x * p_y - 2 * n_y * p_x) *
                (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_z * (n_x * s_23 - n_y * s_13)) /
                pow(nTSigman, 2) +
            pow(-d + nTp, 2) *
                (-2 * n_x * (n_x * s_12 - n_y * s_11) - 2 * n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 2 * n_y * (n_x * s_22 - n_y * s_12) + 2 * n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 2 * n_z * (n_x * s_23 - n_y * s_13)) *
                (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_z * (n_x * s_23 - n_y * s_13)) /
                pow(nTSigman, 3);
  H[1][2] = (-2 * n_x * p_y + 2 * n_y * p_x) / nTSigman +
            (2 * d + nTp2n) *
                (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
                 n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
                 n_z * (n_x * s_23 - n_y * s_13)) /
                pow(nTSigman, 2);
  H[2][0] = H[0][2];
  H[2][1] = H[1][2];
  H[2][2] = 2 / nTSigman;

  G.x = (-d + nTp) * (2 * cosPhi * n_z * p_x + 2 * n_z * p_y * sinPhi - 2 * p_z * sinTheta) / nTSigman +
        pow(-d + nTp, 2) *
            (-cosPhi * n_z * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
             n_x * (cosPhi * n_z * s_11 + n_z * s_12 * sinPhi - s_13 * sinTheta) -
             n_y * (cosPhi * n_z * s_12 + n_z * s_22 * sinPhi - s_23 * sinTheta) -
             n_z * sinPhi * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
             n_z * (cosPhi * n_z * s_13 + n_z * s_23 * sinPhi - s_33 * sinTheta) +
             sinTheta * (n_x * s_13 + n_y * s_23 + n_z * s_33)) /
            pow(nTSigman, 2);
  G.y = (-d + nTp) * (2 * n_x * p_y - 2 * n_y * p_x) / nTSigman +
        pow(-d + nTp, 2) *
            (-n_x * (n_x * s_12 - n_y * s_11) - n_x * (n_x * s_12 + n_y * s_22 + n_z * s_23) -
             n_y * (n_x * s_22 - n_y * s_12) + n_y * (n_x * s_11 + n_y * s_12 + n_z * s_13) -
             n_z * (n_x * s_23 - n_y * s_13)) /
            pow(nTSigman, 2);
  G.z = (2 * d + nTp2n) / nTSigman;
}

vec3 globalizedNewtonDirection(mat3 H, vec3 G) {
  vec3 z = inverse(H) * G;

  float criterion = dot(G, z);

  if (criterion >= min(alpha1, alpha2 * pow(length(z), p)) * dot(z, z)) {
    return z;
  } else {
    return G;
  }
}

void localNormalAndAverage(out vec3 n, out vec3 a, vec3 x, uint pointer) {
  a = vec3(0);
  n = vec3(0);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  float weightsSum = 0;

  for (int i = 0; i < pointer; i++) {
    mat3 M = mat3(modelview);
    mat3 Minv = transpose(M);

    Point p = points[idBuffer[i]];
    vec3 pos = (modelview * p.position).xyz;
    vec3 normal = transpose(Minv) * p.normal.xyz;
    float R = p.radius;
    mat3 sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y,
                      p.covariance2.x, p.covariance1.y,p.covariance2.z,
                      p.covariance2.y, p.covariance2.z, p.covariance1.z);
    
    sigma = M * sigma * Minv;

    float dist = sqrt(dot(x - pos, sigma * (x - pos)));

    float w = exp(-dist*dist / (R*R));
    n += w * normal;
    a += w * pos;
    weightsSum += w;
  }

  n = normalize(n);
  a /= weightsSum;
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  uint pointer = imageLoad(pointerTexture, coords).r;

  if(pointer == 0){
    fcolor = vec4(0);
    return;
  }

  // cache points in local storage
  for (int i = 0; i < pointer; i++) {
    uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
    idBuffer[i] = id;
  }

  // vec4 acc = vec4(0);
  // vec4 color;

  // vec3 avgNormal;
  // vec3 center;
  // vec3 viewCenter;
  // for (int i = 0; i < pointer; i++) {
  //   uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
  //   Point p = points[id];
  //   color += p.color;
  //   center += p.position.xyz;
  //   viewCenter += (modelview * p.position).xyz;
  //   avgNormal += p.normal.xyz;
  // }

  // avgNormal /= pointer;
  // avgNormal = normalize(avgNormal);
  // center /= pointer;
  // viewCenter /= pointer;

  vec3 fragWorldPos = texture(positionTexture, uv).xyz;
  vec3 fragViewPos = texture(viewposTexture, uv).xyz;
  float d0 = fragViewPos.z;
  // vec3 normal = avgNormal;

  // float d = 0;

  // mat3 firstH;
  // vec3 firstG;

  // mat3 AAt = mat3(0);
  // vec3 Aty = vec3(0);

  float dd = 0;

  // for (int i = 0; i < pointer; i++) {
  //   uint id = imageLoad(indexTexture, ivec3(coords, i)).r;

  //   Point p = points[id];
  //   vec3 pos = ((modelview * p.position).xyz);

  //   float R = p.radius;
  //   float dist = length(pos - fragViewPos);
  //   // float w = R / dist - 1;
  //   float w = pow(1 - dist / (R + 0.01), 4) * (4 * dist / (R + 0.01) + 1);

  //   vec2 xy = pos.xy;
  //   float z = -pos.z;

  //   // w = 1;

  //   mat3 a = outerProduct(vec3(xy, 1), vec3(xy, 1));
  //   AAt += w * a;

  //   Aty += w * z * vec3(xy, 1);

  //   dd += z;
  // }

  // vec3 n = inverse(AAt) * Aty;

  // n = normalize(n);

  //   if (pointer > 4) {
  //   d = dot(n, vec3(fragViewPos.xy, 1.0));
  // } else {
  //   d = dd;
  // }

  // mat3 A = mat3(0);

  // for (int i = 0; i < pointer; i++) {
  //   uint id = imageLoad(indexTexture, ivec3(coords, i)).r;

  //   Point p = points[id];
  //   vec3 pos = ((modelview * p.position).xyz) - viewCenter;

  //   float R = p.radius;
  //   float dist = length(pos - (fragViewPos - viewCenter));
  //   // float w = R / dist - 1;
  //   float w = pow(1 - dist / (R + 0.01), 4) * (4 * dist / (R + 0.01) + 1);
  //   // w = 1;
  //   mat3 a = outerProduct(pos, pos);
  //   A += w * a;

  //   dd += -pos.z;
  // }

  // vec3 eigs = eigenvalues(A);

  // float minEig = min3(eigs);

  // dd /= pointer;
  // float L1 = 0;
  // float L2 = 0;
  // if (minEig == eigs.x) {
  //   L1 = eigs.y;
  //   L2 = eigs.z;
  // } else if (minEig == eigs.y) {
  //   L1 = eigs.x;
  //   L2 = eigs.z;
  // } else {
  //   L1 = eigs.x;
  //   L2 = eigs.y;
  // }
  // vec3 n = vec3(0);
  // mat3 B = (A - mat3(1) * L1) * (A - mat3(1) * L2);
  // if (length(B[0]) != 0) {
  //   n = normalize(B[0]);
  // } else if (length(B[1]) != 0) {
  //   n = normalize(B[1]);
  // } else {
  //   n = normalize(B[2]);
  // }

  // if (dot(n, -fragViewPos) < 0) {
  //   n = -n;
  // }

  // d = dot(fragViewPos.xyz, n);
  // dd = d;

  // float theta = acos(n.z);
  // float phi = atan(n.y, n.z);

  // for (int iteration = 0; iteration < 10; iteration++) {
  //   float loss = 0;
  //   mat3 H = mat3(0);
  //   vec3 G = vec3(0);
  //   vec3 n = vec3(cos(phi) * sin(theta), sin(phi) * sin(theta), cos(theta));
  //   for (int i = 0; i < pointer; i++) {
  //     uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
  //     Point p = points[id];

  //     vec3 pos = ((modelview * p.position).xyz) - viewCenter;

  //     float R = p.radius;
  //     float dist = length(pos - (fragViewPos - viewCenter));
  //     // float w = R / dist - 1;
  //     float w = pow(1 - dist / (R + 0.01), 4) * (4 * dist / (R + 0.01) + 1);
  //     mat3 Sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y, p.covariance2.x, p.covariance1.y,
  //                       p.covariance2.z, p.covariance2.y, p.covariance2.z, p.covariance1.z);

  //     mat3 localH = mat3(0);
  //     vec3 localG = vec3(0);

  //     Hessian_and_grad(localH, localG, pos, Sigma, theta, phi, d);
  //     H += w * localH;
  //     G -= w * localG;

  //     loss += w * (pow(dot(n, pos) - d, 2) / (dot(n, Sigma * n)));
  //   }

  //   // test points
  //   // vec3 p1 = vec3(0.1, 0, 0);
  //   // vec3 p2 = vec3(1, 1, 0);
  //   // vec3 p3 = vec3(-0.1, 0, 1);
  //   // vec3 p4 = vec3(1, 1, 1);
  //   // mat3 Sigma = mat3(1);
  //   // {
  //   //   mat3 localH = mat3(0);
  //   //   vec3 localG = vec3(0);

  //   //   Hessian_and_grad(localH, localG, p1, Sigma, theta, phi, d);
  //   //   H += localH;
  //   //   G -= localG;
  //   //   loss += pow(dot(n, p1) - d, 2) / (dot(n, Sigma * n));
  //   // }
  //   // {
  //   //   mat3 localH = mat3(0);
  //   //   vec3 localG = vec3(0);

  //   //   Hessian_and_grad(localH, localG, p2, Sigma, theta, phi, d);
  //   //   H += localH;
  //   //   G -= localG;
  //   //   loss += pow(dot(n, p2) - d, 2) / (dot(n, Sigma * n));
  //   // }
  //   // {
  //   //   mat3 localH = mat3(0);
  //   //   vec3 localG = vec3(0);

  //   //   Hessian_and_grad(localH, localG, p3, Sigma, theta, phi, d);
  //   //   H += localH;
  //   //   G -= localG;
  //   //   loss += pow(dot(n, p3) - d, 2) / (dot(n, Sigma * n));
  //   // }
  //   // {
  //   //   mat3 localH = mat3(0);
  //   //   vec3 localG = vec3(0);

  //   //   Hessian_and_grad(localH, localG, p4, Sigma, theta, phi, d);
  //   //   H += localH;
  //   //   G -= localG;
  //   //   loss += pow(dot(n, p4) - d, 2) / (dot(n, Sigma * n));
  //   // }

  //   // solve newton iteration with hessian

  //   vec3 z = globalizedNewtonDirection(H, G);

  //   // backtracking line search
  //   float tau = 1;
  //   // while (true) {
  //   //   float L = 0;
  //   //   float theta2 = theta + tau * z.x;
  //   //   float phi2 = phi + tau * z.y;
  //   //   float d2 = d + tau * z.z;
  //   //   vec3 n = vec3(cos(phi2) * sin(theta2), sin(phi2) * sin(theta2), cos(theta2));
  //   //   for (int i = 0; i < pointer; i++) {
  //   //     uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
  //   //     Point p = points[id];
  //   //     float R = p.radius;
  //   //     float dist = length(fragWorldPos - p.position.xyz);
  //   //     // float w = R / dist - 1;
  //   //     float w = pow(1 - dist / (R + 0.01), 4) * (4 * dist / (R + 0.01) + 1);
  //   //     mat3 Sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y, p.covariance2.x, p.covariance1.y,
  //   //                       p.covariance2.z, p.covariance2.y, p.covariance2.z, p.covariance1.z);
  //   //     L += w * (pow(dot(n, p.position.xyz - center) - d2, 2) / (dot(n, Sigma * n)));
  //   //   }

  //   //   // L += pow(dot(n, p1) - d2, 2) / (dot(n, Sigma * n));
  //   //   // L += pow(dot(n, p2) - d2, 2) / (dot(n, Sigma * n));
  //   //   // L += pow(dot(n, p3) - d2, 2) / (dot(n, Sigma * n));
  //   //   // L += pow(dot(n, p4) - d2, 2) / (dot(n, Sigma * n));

  //   //   if (L <= (loss + gamma * tau * dot(G, z))) {
  //   //     break;
  //   //   } else {
  //   //     tau = tau * beta;
  //   //   }
  //   // }
  //   z = inverse(H) * G;
  //   theta += tau * z.x;
  //   phi += tau * z.y;
  //   d += tau * z.z;

  //   firstG = G;
  // }

  // compute view ray ~ plane intersection

  // color /= pointer;

  // normal = vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
  // normal = int(pointer < 4) * avgNormal + int(pointer >= 4) * normal;
  // if (normal.z < 0) {
  //   normal = -normal;
  // }
  // if (avgNormal.z < 0) {
  //   avgNormal = -avgNormal;
  // }

  // if (pointer < 4) {
  //   normal = avgNormal;
  // }

  // if (dot(normal, avgNormal) < 0) {
  //   normal = avgNormal;
  // }

  // vec3 p0 = d * normal;
  // p0 = (modelview * vec4(p0, 1.0)).xyz;
  // normal = mat3(modelview) * normal;
  // d = dot(p0, normal);

  // vec3 viewPos = normalize(texture(viewposTexture, uv).xyz);
  // float alpha = d / dot(normal, -viewPos);
  // vec3 p = alpha * (-viewPos);

  // fcolor = vec4(vec3(abs(p.z) / 8), 1);

  // normal = vec3(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
  // if (dot(n, -fragViewPos) < 0) {
  //   n = -n;
  // }
  // d = dot(fragViewPos.xyz, normal) - d;

  // almost orthogonal projection
  vec3 l0 = vec3(0,0,0);
  vec3 viewDir = -normalize(fragViewPos - l0);
  
  vec3 x = fragViewPos;
  vec3 x0 = x;
  for (int iter = 0; iter < 5; iter++) {
    vec3 a;
    vec3 n;
    localNormalAndAverage(n, a, x, pointer);
    float f = dot(n, x0 - a);
    x = x0 - f * n;

    float alpha = dot(x - l0, n) / dot(viewDir, n);
    x = l0 + alpha*viewDir;
  }

  dd = x.z;

  // if (pointer < 4) {
  //   dd = d0;
  // }

  float diff = abs(dd - fragViewPos.z);

  //points[idBuffer[0]].position = points[idBuffer[0]].position + vec4(0.001, 0.0, 0.0, 0.0);

  fcolor = vec4(-dd);
}