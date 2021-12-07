#include "globalstate.h"

GLuint g_renderTarget = 0;

bool g_anisotropic = true;
bool g_colorcodeCurvature = false;
bool g_showNormals = false;
bool g_mlsSecondPass = false;
bool g_edgeRemoval = false;
float g_edgeThreshold = 0.05f;

float g_mlsScaleParam = 5.0f;

float g_visCurvatureMax = 0.5f;
float g_visCurvatureMin = 0.0f;

float g_mlsEpsilon = 1e-3;

float g_histDz = 0.02f;
unsigned int g_histThreshold = 8U;
bool g_useProbability = 1;
