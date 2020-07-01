#version 450 core
#extension GL_ARB_fragment_shader_interlock : require

layout(pixel_interlock_unordered) in;

smooth in vec3 vColor;
smooth in vec3 viewPos;
flat in vec3 viewCenter;
flat in vec3 viewNormal;

uniform layout(binding = 2, r32ui) coherent restrict uimage2D pointerTexture;
uniform layout(binding = 3, rgba32f) coherent restrict image2DArray matAtyTexture;

layout(location = 0) uniform sampler2D depthBuffer;

uniform int viewportWidth;
uniform int viewportHeight;

out vec4 fcolor;

void loadMatAndAty(out float mat[5][5], out float[5] aty, in ivec2 coords) {
  vec4 tex0 = imageLoad(matAtyTexture, ivec3(coords, 0));
  vec4 tex1 = imageLoad(matAtyTexture, ivec3(coords, 1));
  vec4 tex2 = imageLoad(matAtyTexture, ivec3(coords, 2));
  vec4 tex3 = imageLoad(matAtyTexture, ivec3(coords, 3));

  // we have to define a convention on how a symmetric 5x5 matrix is stored in 4 vec4 textures:
  // the values are stored sequentially starting from the main diagonal and then moving to
  // the next "side" diagonal. This means the tex0.x is mat[0][0], tex1.y is mat[1][0] and mat[0][1], etc.
  mat[0][0] = tex0.x;
  mat[1][1] = tex0.y;
  mat[2][2] = tex0.z;
  mat[3][3] = tex0.w;
  mat[4][4] = tex1.x;

  mat[1][0] = tex1.y;
  mat[0][1] = tex1.y;
  mat[1][2] = tex1.z;
  mat[2][1] = tex1.z;
  mat[3][2] = tex1.w;
  mat[2][3] = tex1.w;
  mat[4][3] = tex2.x;
  mat[3][4] = tex2.x;

  mat[2][0] = tex2.y;
  mat[0][2] = tex2.y;
  mat[3][1] = tex2.z;
  mat[1][3] = tex2.z;
  mat[2][4] = tex2.w;
  mat[4][2] = tex2.w;

  mat[3][0] = tex3.x;
  mat[0][3] = tex3.x;
  mat[4][1] = tex3.y;
  mat[1][4] = tex3.y;

  mat[4][0] = tex3.z;
  mat[0][4] = tex3.z;

  vec4 tex4 = imageLoad(matAtyTexture, ivec3(coords, 4));

  aty[0] = tex4.x;
  aty[1] = tex4.y;
  aty[2] = tex4.z;
  aty[3] = tex4.w;
  aty[4] = tex3.w;
}

void storeMatAndAty(in float[5][5] mat, in float[5] aty, in ivec2 coords) {
  vec4 tex0 = vec4(mat[0][0], mat[1][1], mat[2][2], mat[3][3]);
  vec4 tex1 = vec4(mat[4][4], mat[1][0], mat[2][1], mat[3][2]);
  vec4 tex2 = vec4(mat[4][3], mat[2][0], mat[3][1], mat[4][2]);
  vec4 tex3 = vec4(mat[3][0], mat[4][1], mat[4][0], aty[4]);

  imageStore(matAtyTexture, ivec3(coords, 0), tex0);
  imageStore(matAtyTexture, ivec3(coords, 1), tex1);
  imageStore(matAtyTexture, ivec3(coords, 2), tex2);
  imageStore(matAtyTexture, ivec3(coords, 3), tex3);

  vec4 tex4 = vec4(aty[0], aty[1], aty[2], aty[3]);
  imageStore(matAtyTexture, ivec3(coords, 4), tex4);
}

void matadd_inplace(inout float[5][5] dst, in float[5][5] src) {
  for (int i = 0; i < dst.length(); i++) {
    for (int j = 0; j < dst[i].length(); j++) {
      dst[i][j] += src[i][j];
    }
  }
}

void matadd(out float[5][5] dst, in float[5][5] matrix1, in float[5][5] matrix2) {
  for (int i = 0; i < dst.length(); i++) {
    for (int j = 0; j < dst[i].length(); j++) {
      dst[i][j] = matrix1[i][j] + matrix2[i][j];
    }
  }
}

void addOuterProducts(inout float[5][5] dst, in float[5] pos, in float[5] dx, in float[5] dy) {
  for (int i = 0; i < dst.length(); i++) {
    for (int j = 0; j < dst[i].length(); j++) {
      dst[i][j] += ((pos[i] + pos[j]) + (dx[i] + dx[j]) + (dy[i] + dy[j]));
    }
  }
}

void matMulVec(out float[5] dst, in float[5][5] mat, out float[5] vec) {
  for (int i = 0; i < dst.length(); i++) {
    dst[i] = 0;
    for (int j = 0; j < vec.length(); j++) {
      dst[i] += mat[i][j];
    }
  }
}

void scalarMult_inplace(inout float[5] dst, in float lambda) {
  for (int i = 0; i < dst.length(); i++) {
    dst[i] *= lambda;
  }
}

void accAtY(inout float[5] dst, in float[5] pos, in float yPos, in float[5] dx, in float yDx, in float[5] dy,
            in float yDy) {
  for (int i = 0; i < dst.length(); i++) {
    dst[i] += (yPos * pos[i] + yDx * dx[i] + yDy * dy[i]);
  }
}

void choleskyDecompose(out float[5][5] L, in float[5][5] A) {
  // Cholesky-Banachiewicz algorithm
  for (int i = 0; i < L.length(); i++) {
    for (int j = 0; j < L[0].length(); j++) {
      L[i][j] = 0;
    }
  }

  for (int i = 0; i < A.length(); i++) {
    for (int j = 0; j <= i; j++) {
      float sum = 0;
      if (j == i) {
        for (int k = 0; k < j; k++) {
          sum += pow(L[j][k], 2);
        }
        L[j][j] = sqrt(A[j][j] - sum);
      } else {
        // Evaluating L(i,j)
        // Using L(j, j)
        for (int k = 0; k < j; k++) {
          sum += (L[i][k] * L[j][k]);
        }
        L[i][j] = (A[i][j] - sum) / L[j][j];
      }
    }
  }
}

// solves Ax = b for symmetric positive definite A
void choleskySolve(out float[5] dst, in float[5][5] A, in float[5] b) {
  float[5][5] lower;

  choleskyDecompose(lower, A);

  // forward substitution (solve Ly = b)
  float[5] y;
  for (int i = 0; i < y.length(); i++) {
    float sum = 0;
    y[i] = 0;
    for (int j = 0; j < i; j++) {
      sum += lower[i][j] * y[j];
    }
    y[i] = (b[i] - sum) / lower[i][i];
  }

  // backward substitution (solve L^Tx = y)
  for (int i = dst.length() - 1; i >= 0; i--) {
    float sum = 0;
    dst[i] = 0;
    for (int j = dst.length() - 1; j > i; j--) {
      sum += lower[j][i] * dst[j]; // access lower as if it was transposed
    }
    dst[i] = (y[i] - sum) / lower[i][i];
  }
}

void main() {
  vec2 uv = vec2(gl_FragCoord.x / viewportWidth, gl_FragCoord.y / viewportHeight);
  float d = texture(depthBuffer, uv).x;
  if (gl_FragCoord.z > d) {
    discard;
  }

  ivec2 coords = ivec2(gl_FragCoord.xy);
  vec3 localFrame = viewPos - viewCenter;
  vec2 dxdy = viewNormal.z / viewNormal.xy;

  beginInvocationInterlockARB();

  float[5][5] AAt;
  float[5] Aty;
  loadMatAndAty(AAt, Aty, coords);

  float[5] posVector = {1, localFrame.x, localFrame.x * localFrame.x, localFrame.y, localFrame.y * localFrame.y};
  float[5] dxVector = {0, 1, 2 * localFrame.x, 0, 0};
  float[5] dyVector = {0, 0, 0, 1, 2 * localFrame.y};
  addOuterProducts(AAt, posVector, dxVector, dyVector);
  accAtY(Aty, posVector, -viewCenter.z, dxVector, dxdy.x, dyVector, dxdy.y);

  storeMatAndAty(AAt, Aty, coords);

  uint pointer = imageAtomicAdd(pointerTexture, coords, 1);

  endInvocationInterlockARB();

  pointer = imageLoad(pointerTexture, coords).r;

  // we need at least 5 points to construct a second order curve c(x,y) = a0 + a1*x + a2*y + a3*x^2 + a4*y^2
  float depth = -viewPos.z;
  float[5] w;
  if (pointer >= 5) {
    float AAt[5][5];
    float Aty[5];
    loadMatAndAty(AAt, Aty, coords);
    choleskySolve(w, AAt, Aty);

    // normalized viewing ray direction
    vec3 d = normalize(viewPos.xyz);

    // r(alpha) = alpha*d
    float denominator = w[3] * d.x * d.x + w[4] * d.y * d.y;
    float p = (w[1] * d.x + w[2] * d.y - d.z) * denominator;
    float q = w[0] * denominator;
    float disc = (p / 2) * (p / 2) - q;
    if (disc > 0) {
      float alpha1 = -p / 2 + sqrt(disc);
      float alpha2 = -p / 2 - sqrt(disc);

      vec3 p1 = alpha1 * d;
      vec3 p2 = alpha2 * d;

      vec3 p0;
      if (distance(p1, vec3(viewPos.xy, -viewPos.z)) < distance(p2, vec3(viewPos.xy, -viewPos.z))) {
        p0 = p1;
      } else {
        p0 = p2;
      }
      depth = p0.z;
    }
  }

  d = abs(depth + viewPos.z);
  fcolor = vec4(depth, d, 0.0, 1.0);

  vec4 debug = vec4(w[0], w[1], w[2], w[3]);
  imageStore(matAtyTexture, ivec3(coords, 0), debug);

  // debugging
  // float[5][5] A;
  // A[0][0] = 2;
  // A[0][1] = 1;
  // A[0][2] = 1;
  // A[0][3] = 1;
  // A[0][4] = 1;

  // A[1][0] = 1;
  // A[1][1] = 2;
  // A[1][2] = 1;
  // A[1][3] = 1;
  // A[1][4] = 1;

  // A[2][0] = 1;
  // A[2][1] = 1;
  // A[2][2] = 2;
  // A[2][3] = 1;
  // A[2][4] = 1;

  // A[3][0] = 1;
  // A[3][1] = 1;
  // A[3][2] = 1;
  // A[3][3] = 2;
  // A[3][4] = 1;

  // A[4][0] = 1;
  // A[4][1] = 1;
  // A[4][2] = 1;
  // A[4][3] = 1;
  // A[4][4] = 2;

  // float[5][5] L;

  // choleskyDecompose(L, A);

  // float[5] zeros = {0, 0, 0, 0, 0};

  // ivec2 coords = ivec2(gl_FragCoord.xy);

  // storeMatAndAty(L, zeros, coords);

  // fcolor = vec4(1.0, 0.0, 0.0, 1.0);
}