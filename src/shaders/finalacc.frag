#version 450 core

in vec2 TexCoords;

uniform layout(binding = 0, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 1, r32ui) coherent restrict uimage2DArray indexTexture;

uniform layout(location = 0) sampler2D positionTexture;

uniform int viewportWidth;
uniform int viewportHeight;

uniform int iterationVis;

struct Point {
  vec4 position;
  vec4 normal;
  vec4 covariance1;
  vec4 covariance2;
  vec4 color;
  float confidence;
  float radius;
};

layout(std430, binding = 0) buffer shader_data { Point points[]; };

out vec4 fcolor;

void matadd_inplace(inout float[5][5] dst, in float[5][5] src) {
  for (int i = 0; i < dst.length(); i++) {
    for (int j = 0; j < dst[i].length(); j++) {
      dst[i][j] += src[i][j];
    }
  }
}

void vecadd_inplace(inout float[5] dst, in float[5] src) {
  for (int i = 0; i < dst.length(); i++) {
    dst[i] += src[i];
  }
}

void vecadd_inplace_f(inout float[5] dst, in float[5] src, float f) {
  for (int i = 0; i < dst.length(); i++) {
    dst[i] += f * src[i];
  }
}

void matMulVec(out float[5] dst, in float[5][5] mat, in float[5] vec) {
  for (int i = 0; i < dst.length(); i++) {
    dst[i] = 0;
    for (int j = 0; j < vec.length(); j++) {
      dst[i] += vec[j] * mat[i][j];
    }
  }
}

void Grad_and_Hessian(out float[5][5] H, out float[5] G, in vec3 p, in vec3 n, in mat3 Sigma, in float d) {
  float nTp = dot(n, p);
  float nTp2n = -2 * nTp;
  vec3 nSigma = Sigma * n;
  float nTSigman = dot(n, nSigma);
  float nSigma1_2n = -2 * nSigma.x;
  float nSigma2_2n = -2 * nSigma.y;
  float nSigma3_2n = -2 * nSigma.z;
  float nsigma1_4n = 2 * nSigma1_2n;
  float nsigma2_4n = 2 * nSigma2_2n;
  float nsigma3_4n = 2 * nSigma3_2n;
  float p_x = p.x;
  float p_y = p.y;
  float p_z = p.z;
  float s_11 = Sigma[0][0];
  float s_12 = Sigma[0][1];
  float s_13 = Sigma[0][2];
  float s_22 = Sigma[1][1];
  float s_23 = Sigma[1][2];
  float s_33 = Sigma[2][2];

  H[0][0] = 4 * nSigma1_2n * p_x * (-d + nTp) / pow(nTSigman, 2) +
            nSigma1_2n * nsigma1_4n * pow(-d + nTp, 2) / pow(nTSigman, 3) + 2 * pow(p_x, 2) / nTSigman -
            2 * s_11 * pow(-d + nTp, 2) / pow(nTSigman, 2);
  H[0][1] = 2 * nSigma1_2n * p_y * (-d + nTp) / pow(nTSigman, 2) +
            nSigma1_2n * nsigma2_4n * pow(-d + nTp, 2) / pow(nTSigman, 3) +
            2 * nSigma2_2n * p_x * (-d + nTp) / pow(nTSigman, 2) + 2 * p_x * p_y / nTSigman -
            2 * s_12 * pow(-d + nTp, 2) / pow(nTSigman, 2);
  H[0][2] = 2 * nSigma1_2n * p_z * (-d + nTp) / pow(nTSigman, 2) +
            nSigma1_2n * nsigma3_4n * pow(-d + nTp, 2) / pow(nTSigman, 3) +
            2 * nSigma3_2n * p_x * (-d + nTp) / pow(nTSigman, 2) + 2 * p_x * p_z / nTSigman -
            2 * s_13 * pow(-d + nTp, 2) / pow(nTSigman, 2);
  H[0][3] = nSigma1_2n * (2 * d + nTp2n) / pow(nTSigman, 2) - 2 * p_x / nTSigman;
  H[1][0] = H[0][1];
  H[1][1] = 4 * nSigma2_2n * p_y * (-d + nTp) / pow(nTSigman, 2) +
            nSigma2_2n * nsigma2_4n * pow(-d + nTp, 2) / pow(nTSigman, 3) + 2 * pow(p_y, 2) / nTSigman -
            2 * s_22 * pow(-d + nTp, 2) / pow(nTSigman, 2);
  H[1][2] = 2 * nSigma2_2n * p_z * (-d + nTp) / pow(nTSigman, 2) +
            nSigma2_2n * nsigma3_4n * pow(-d + nTp, 2) / pow(nTSigman, 3) +
            2 * nSigma3_2n * p_y * (-d + nTp) / pow(nTSigman, 2) + 2 * p_y * p_z / nTSigman -
            2 * s_23 * pow(-d + nTp, 2) / pow(nTSigman, 2);
  H[1][3] = nSigma2_2n * (2 * d + nTp2n) / pow(nTSigman, 2) - 2 * p_y / nTSigman;
  H[2][0] = H[0][2];
  H[2][1] = H[1][2];
  H[2][2] = 4 * nSigma3_2n * p_z * (-d + nTp) / pow(nTSigman, 2) +
            nSigma3_2n * nsigma3_4n * pow(-d + nTp, 2) / pow(nTSigman, 3) + 2 * pow(p_z, 2) / nTSigman -
            2 * s_33 * pow(-d + nTp, 2) / pow(nTSigman, 2);
  H[2][3] = nSigma3_2n * (2 * d + nTp2n) / pow(nTSigman, 2) - 2 * p_z / nTSigman;
  H[3][0] = H[0][3];
  H[3][1] = H[1][3];
  H[3][2] = H[2][3];
  H[3][3] = 2 / nTSigman;

  G[0] = -(nSigma1_2n * pow(-d + nTp, 2) / pow(nTSigman, 2) + 2 * p_x * (-d + nTp) / nTSigman);
  G[1] = -(nSigma2_2n * pow(-d + nTp, 2) / pow(nTSigman, 2) + 2 * p_y * (-d + nTp) / nTSigman);
  G[2] = -(nSigma3_2n * pow(-d + nTp, 2) / pow(nTSigman, 2) + 2 * p_z * (-d + nTp) / nTSigman);
  G[3] = -((2 * d + nTp2n) / nTSigman);
}

// this function only works for our special block matrix structure
void invertBlockMatrix(out float[5][5] dst, in float[5][5] M) {
  mat4 A = mat4(M[0][0], M[1][0], M[2][0], M[3][0], M[0][1], M[1][1], M[2][1], M[3][1], M[0][2], M[1][2], M[2][2],
                M[3][2], M[0][3], M[1][3], M[2][3], M[3][3]);
  vec4 b = vec4(M[0][4], M[1][4], M[2][4], M[3][4]);
  float d = 0;
  mat4 U = inverse(A);
  vec4 v = U * b;
  vec4 w = b * U;

  float c1 = 1 / (d - dot(w, b));
  vec4 c = c1 * v;

  mat4 upperLeft = U + outerProduct(c, w);

  dst[0][0] = upperLeft[0][0];
  dst[0][1] = upperLeft[0][1];
  dst[0][2] = upperLeft[0][2];
  dst[0][3] = upperLeft[0][3];

  dst[1][0] = upperLeft[1][0];
  dst[1][1] = upperLeft[1][1];
  dst[1][2] = upperLeft[1][2];
  dst[1][3] = upperLeft[1][3];

  dst[2][0] = upperLeft[2][0];
  dst[2][1] = upperLeft[2][1];
  dst[2][2] = upperLeft[2][2];
  dst[2][3] = upperLeft[2][3];

  dst[3][0] = upperLeft[3][0];
  dst[3][1] = upperLeft[3][1];
  dst[3][2] = upperLeft[3][2];
  dst[3][3] = upperLeft[3][3];

  dst[4][0] = -c.x;
  dst[4][1] = -c.y;
  dst[4][2] = -c.z;
  dst[4][3] = -c.w;
  dst[4][4] = c1;

  dst[0][4] = -c.x;
  dst[1][4] = -c.y;
  dst[2][4] = -c.z;
  dst[3][4] = -c.w;
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  ivec2 coords = ivec2(gl_FragCoord.xy);
  uint pointer = imageLoad(pointerTexture, coords).r;

  vec4 acc = vec4(0);
  vec4 color;

  vec3 avgNormal;
  vec3 center;

  for (int i = 0; i < pointer; i++) {
    uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
    Point p = points[id];
    color += p.color;
    center += p.position.xyz;
    avgNormal += p.normal.xyz;
  }

  avgNormal /= pointer;
  avgNormal = normalize(avgNormal);
  center /= pointer;

  vec3 normal = avgNormal;
  float d = -1000;

  mat4 debug = mat4(0);
  vec4 gradDebug = vec4(0);

  normal = normalize(vec3(0.5, 1, 20));

  for (int iteration = 0; iteration < 10; iteration++) {
    float loss = 0;
    float[5][5] H;
    float[5] G = {0, 0, 0, 0, 0};
    for (int i = 0; i < H.length(); i++) {
      for (int j = 0; j < H[0].length(); j++) {
        H[i][j] = 0;
      }
    }
    // for (int i = 0; i < pointer; i++) {
    //   uint id = imageLoad(indexTexture, ivec3(coords, i)).r;
    //   Point p = points[id];
    //   mat3 Sigma = mat3(p.covariance1.x, p.covariance2.x, p.covariance2.y, p.covariance2.x, p.covariance1.y,
    //                     p.covariance2.z, p.covariance2.y, p.covariance2.z, p.covariance1.z);

    //   float[5][5] localH;
    //   float[5] localG;

    //   Grad_and_Hessian(localH, localG, vec3(p.position) - center, normal, Sigma, d);
    //   matadd_inplace(H, localH);
    //   vecadd_inplace(G, localG);
    // }

    // test points
    vec3 p1 = vec3(-1.0, 1.0, 1.0);
    vec3 p2 = vec3(-1.0, -1.0, -1.0);
    vec3 p3 = vec3(1.0, -1.0, 1.0);
    vec3 p4 = vec3(1.0, 1.0, -1.0);
    mat3 Sigma = mat3(1);
    {
      float[5][5] localH;
      float[5] localG;
      Grad_and_Hessian(localH, localG, p1, normal, Sigma, d);
      matadd_inplace(H, localH);
      vecadd_inplace(G, localG);
    }
    {
      float[5][5] localH;
      float[5] localG;
      Grad_and_Hessian(localH, localG, p2, normal, Sigma, d);
      matadd_inplace(H, localH);
      vecadd_inplace(G, localG);
    }
    {
      float[5][5] localH;
      float[5] localG;
      Grad_and_Hessian(localH, localG, p3, normal, Sigma, d);
      matadd_inplace(H, localH);
      vecadd_inplace(G, localG);
    }
    {
      float[5][5] localH;
      float[5] localG;
      Grad_and_Hessian(localH, localG, p4, normal, Sigma, d);
      matadd_inplace(H, localH);
      vecadd_inplace(G, localG);
    }

    // solve newton iteration with hessian
    float[5] updateVec = {0, 0, 0, 0, 0};
    float[5][5] Hinv;
    H[4][0] = 2 * normal.x;
    H[4][1] = 2 * normal.y;
    H[4][2] = 2 * normal.z;
    H[4][3] = 0;
    H[4][4] = 0;
    H[0][4] = H[4][0];
    H[1][4] = H[4][1];
    H[2][4] = H[4][2];
    H[3][4] = H[4][3];
    invertBlockMatrix(Hinv, H);
    G[4] = -(pow(length(normal), 2) - 1);
    matMulVec(updateVec, Hinv, G);

    normal += vec3(updateVec[0], updateVec[1], updateVec[2]);
    d += updateVec[3];

    debug = mat4(Hinv[0][0], Hinv[1][0], Hinv[2][0], Hinv[3][0], Hinv[0][1], Hinv[1][1], Hinv[2][1], Hinv[3][1],
                 Hinv[0][2], Hinv[1][2], Hinv[2][2], Hinv[3][2], Hinv[0][3], Hinv[1][3], Hinv[2][3], Hinv[3][3]);
    if (iteration == iterationVis) {
      gradDebug = vec4(G[0], G[1], G[2], G[3]);
      // gradDebug = vec4(updateVec[0], updateVec[1], updateVec[2], updateVec[3]);
    }
  }

  // compute view ray ~ plane intersection

  color /= pointer;

  // normal = int(pointer < 4) * avgNormal + int(pointer >= 4) * normal;

  fcolor = vec4(gradDebug);
  fcolor = vec4(normal, 1);
}