#pragma once
#include <glad/glad.h>

// camera parameters
const int WIDTH = 640;
const int HEIGHT = 480;
const float FX = 528.0f;
const float FY = 528.0f;
const float CX = WIDTH / 2.0f;
const float CY = HEIGHT / 2.0f;
static const float NEAR = 0.01f;
static const float FAR = 8.0f;

extern GLuint g_renderTarget;

extern bool g_anisotropic;

extern float g_mlsScaleParam;