#include "globalstate.h"

GLuint g_renderTarget = 0;

bool g_anisotropic = true;
bool g_colorcodeDepth = false;
bool g_showNormals = false;
bool g_mlsSecondPass = false;

float g_mlsScaleParam = 5.0f;

float g_depthMax = 4.0f;
float g_depthMin = 0.0f;
