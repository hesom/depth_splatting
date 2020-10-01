#include "globalstate.h"

GLuint g_renderTarget = 0;

bool g_anisotropic = true;
bool g_colorcodeCurvature = false;
bool g_showNormals = false;
bool g_mlsSecondPass = false;

float g_mlsScaleParam = 5.0f;

float g_visCurvatureMax = 8.0f;
float g_visCurvatureMin = 0.0f;

float g_mlsEpsilon = 1e-3;
