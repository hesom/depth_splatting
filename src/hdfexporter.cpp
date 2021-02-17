#include "hdfexporter.h"

#include <hdf5.h>

cudaGraphicsResource_t splatting::HDFExporter::m_bufferGraphicsResource = 0; 
size_t splatting::HDFExporter::m_bufferSize = 0;
splatting::Point* splatting::HDFExporter::m_bufferArray = nullptr;
cudaGraphicsResource_t splatting::HDFExporter::m_indexGraphicsResource = 0;
cudaArray_t splatting::HDFExporter::m_indexArray = 0;
cudaTextureObject_t splatting::HDFExporter::m_indexTextureObject = 0;
cudaGraphicsResource_t splatting::HDFExporter::m_accCountGraphicsResource = 0;
cudaArray_t splatting::HDFExporter::m_accCountArray = 0;
cudaTextureObject_t splatting::HDFExporter::m_accCountTextureObject = 0;
float* splatting::HDFExporter::m_cudaResultBuffer = nullptr;
float* splatting::HDFExporter::m_resultBuffer = nullptr;

void splatting::HDFExporter::exportPclMls(splatting::PointCloudMLS* pcl, splatting::Mesh* mesh, Camera& camera) {
  if(pcl->size() == 0)
    return;
 
  //Fill result buffer
  computeResultBuffer(pcl, camera.Position);

  //Create file
  hid_t fileId = H5Fcreate("file.h5", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  hsize_t rawpointsRank[4] = { (hsize_t)pcl->m_frameBufferWidth, (hsize_t)pcl->m_frameBufferHeight, NUM_CLOSEST, 15 };
  hid_t rawpointsSpaceId = H5Screate_simple(4, rawpointsRank, NULL);
  hid_t rawpointsId = H5Dcreate2(fileId, "/rawpoints", H5T_IEEE_F32LE, rawpointsSpaceId, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  hsize_t groundtruthRank[2] = { (hsize_t)pcl->m_frameBufferWidth, (hsize_t)pcl->m_frameBufferHeight };
  hid_t groundtruthSpaceId = H5Screate_simple(2, groundtruthRank, NULL);
  hid_t groundtruthId = H5Dcreate2(fileId, "/groundtruth", H5T_IEEE_F32LE, groundtruthSpaceId, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

  //Create attributes
  const uint32_t attrCount = 3;
  hsize_t attrRanks[] = { 3, 1, 1 };
  const char* attrNames[] = { "cameraPosition", "cameraYaw", "cameraPitch" };
  float attrData[attrCount][3] = { { camera.Position.x, camera.Position.y, camera.Position.z }, { camera.Yaw }, { camera.Pitch } };
  //Write attributes
  hid_t attrSpaces[attrCount];
  hid_t attrIds[attrCount];
  for(uint32_t i = 0; i < attrCount; i++) {
    attrSpaces[i] = H5Screate_simple(1, attrRanks+i, NULL);
    attrIds[i] = H5Acreate2(fileId, attrNames[i], H5T_IEEE_F32LE, attrSpaces[i], H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(attrIds[i], H5T_NATIVE_FLOAT, attrData[i]);
  }

  //Write points
  H5Dwrite(rawpointsId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, m_resultBuffer);

  //Write groundtruth
  float* groundtruth = mesh->convertToDepthArray();
  float* rotateBuffer = new float[pcl->m_frameBufferWidth*pcl->m_frameBufferHeight];
#pragma omp parallel for
  for(int x = 0; x < pcl->m_frameBufferWidth; x++)
    for(int y = 0; y < pcl->m_frameBufferHeight; y++)
      rotateBuffer[x*pcl->m_frameBufferHeight+y] = groundtruth[y*pcl->m_frameBufferWidth+x];
  H5Dwrite(groundtruthId, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, rotateBuffer);
  delete[] rotateBuffer;
  delete[] groundtruth;

  //Close file
  H5Dclose(groundtruthId);
  H5Sclose(groundtruthSpaceId);
  for(uint32_t i = 0; i < attrCount; i++) {
    H5Aclose(attrIds[i]);
    H5Sclose(attrSpaces[i]);
  }
  H5Dclose(rawpointsId);
  H5Sclose(rawpointsSpaceId);
  H5Fclose(fileId);
}