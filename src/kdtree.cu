#include "kdtree.h"

#include <cassert>
#include <sstream>

#include <cuda.h>
#include <cuda_runtime.h>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

#include "utils.h"

__global__ void initBufferKernel(splatting::Point** buffer, splatting::Point* points, uint32_t pointCount) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if(idx < pointCount)
		buffer[idx] = &points[idx];
}

__global__ void buildTreeKernel(splatting::KdTreeNode* current, float median, uint32_t lowerPointCount, splatting::Axis axis, splatting::KdTreeNode* left, splatting::KdTreeNode* right) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if(idx == 0) {
		left->leaf = true;
		left->axis = axis;
		left->position = 0.0f;
		left->leftChild = nullptr;
		left->rightChild = nullptr;
		left->ancestor = current;
		left->points = current->points;
		left->pointCount = lowerPointCount;
		right->leaf = true;
		right->axis = splatting::Axis::X;
		right->position = 0.0f;
		right->leftChild = nullptr;
		right->rightChild = nullptr;
		right->ancestor = current;
		right->points = current->points+lowerPointCount;
		right->pointCount = current->pointCount-lowerPointCount;
		current->leaf = false;
		current->axis = axis;
		current->position = median;
		current->leftChild = left;
		current->rightChild = right;
		current->points = nullptr;
		current->pointCount = 0;
	}
}

struct PointComparator {
	splatting::Axis axis;

	void setAxis(splatting::Axis axis) {
		this->axis = axis;
	}

	__host__ __device__ bool operator() (splatting::Point* a, splatting::Point* b) { 
		switch(axis) {
			case splatting::Axis::X: return a->position.x < b->position.x; 
			case splatting::Axis::Y: return a->position.y < b->position.y; 
			case splatting::Axis::Z: return a->position.z < b->position.z;
			default: return true;
		}
	} 
} comparator;

splatting::KdTree::KdTree(std::vector<splatting::Point> points, uint64_t maxNodeCount) : KdTree(points, (uint32_t)max(1.0f, floorf(logf(maxNodeCount)/logf(2.0f))-1)) {
}

splatting::KdTree::KdTree(std::vector<splatting::Point> points, uint32_t maxDepth) {
  if(maxDepth == 0)
    maxDepth = floorf(logf(points.size())/logf(2.0f));
  assert(!points.empty());
  assert(maxDepth <= floorf(logf(points.size())/logf(2.0f)));

	//Copy points to device
	size_t bufferSize = points.size()*sizeof(Point);
	checkCudaErrors(cudaMalloc(&m_points, bufferSize));
	checkCudaErrors(cudaMemcpy(m_points, points.data(), bufferSize, cudaMemcpyKind::cudaMemcpyHostToDevice));

	//Create buffer of pointers to points on device
	bufferSize = points.size()*sizeof(Point*);
	checkCudaErrors(cudaMalloc(&m_buffer, bufferSize));
	//Initialize buffer
	size_t blockSize = (size_t)ceilf(points.size()/32.0f);
	dim3 gridDim(blockSize, 1, 1);
	dim3 blockDim(32, 1, 1);
	initBufferKernel<<<gridDim, blockDim>>>(m_buffer, m_points, points.size());

	//Initialize tree root on device
	KdTreeNode root = { true, Axis::X, 0.0f, nullptr, nullptr, nullptr, m_buffer, static_cast<uint32_t>(points.size()) };
	checkCudaErrors(cudaMalloc(&m_root, sizeof(KdTreeNode)));
	checkCudaErrors(cudaMemcpy(m_root, &root, sizeof(KdTreeNode), cudaMemcpyKind::cudaMemcpyHostToDevice));

	//Initialize node buffer
	m_nodes.push_back(m_root);

	//Create tree
  buildTree(m_root, 0, maxDepth, Axis::X);
}

void splatting::KdTree::buildTree(KdTreeNode* current, uint32_t depth, uint32_t maxDepth, Axis axis) {
	if(depth >= maxDepth)
		return;

	//Get information from device
	KdTreeNode hostEntry;
	checkCudaErrors(cudaMemcpy(&hostEntry, current, sizeof(KdTreeNode), cudaMemcpyKind::cudaMemcpyDeviceToHost));

	//Sort
	thrust::device_ptr<Point*> dev_ptr = thrust::device_pointer_cast(hostEntry.points);
	comparator.setAxis(axis);
	thrust::sort(dev_ptr, dev_ptr+hostEntry.pointCount, comparator);

	//Get median
	Point* median1Ptr;
	Point* median2Ptr;
	checkCudaErrors(cudaMemcpy(&median1Ptr, hostEntry.points+hostEntry.pointCount/2-(hostEntry.pointCount%2==0?1:0), sizeof(Point*), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(&median2Ptr, hostEntry.points+hostEntry.pointCount/2, sizeof(Point*), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	Point median1;
	Point median2;
	checkCudaErrors(cudaMemcpy(&median1, median1Ptr, sizeof(Point), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(&median2, median2Ptr, sizeof(Point), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	float median = 0.0f;
	switch(axis) {
		case Axis::X: median = (median1.position.x+median2.position.x)/2.0f; break;
		case Axis::Y: median = (median1.position.y+median2.position.y)/2.0f; break;
		case Axis::Z: median = (median1.position.z+median2.position.z)/2.0f; break;
	}

	//Extend tree
	KdTreeNode* left;
	KdTreeNode* right;
	checkCudaErrors(cudaMalloc(&left, sizeof(KdTreeNode)));
	checkCudaErrors(cudaMalloc(&right, sizeof(KdTreeNode)));
	buildTreeKernel<<<dim3(1,1,1), dim3(1,1,1)>>>(current, median, hostEntry.pointCount/2, axis, left, right);

	//Recursion
  m_nodes.push_back(left);
	buildTree(left, depth+1, maxDepth, static_cast<Axis>((axis+1)%3));
  m_nodes.push_back(right);
	buildTree(right, depth+1, maxDepth, static_cast<Axis>((axis+1)%3));
}

splatting::Point* splatting::KdTree::getPoints() {
	return m_points;
}

splatting::KdTreeNode* splatting::KdTree::getRoot() {
	return m_root;
}

std::vector<splatting::KdTreeNode*> splatting::KdTree::getNodes() {
	return m_nodes;
}

std::string splatting::KdTree::toString() {
  std::stringstream string;

  bool first = true;
	for(KdTreeNode* node : m_nodes) {
	  KdTreeNode hostEntry;
    checkCudaErrors(cudaMemcpy(&hostEntry, node, sizeof(KdTreeNode), cudaMemcpyKind::cudaMemcpyDeviceToHost));
		if(!first)
		  string << ", ";
		first = false;
	  if(hostEntry.leaf) {
      string << "L(" << hostEntry.pointCount << "):[";
      for(uint32_t i = 0; i < hostEntry.pointCount; i++) {
        Point* pointPtr;
        checkCudaErrors(cudaMemcpy(&pointPtr, hostEntry.points+i, sizeof(Point*), cudaMemcpyKind::cudaMemcpyDeviceToHost));
        Point point;
        checkCudaErrors(cudaMemcpy(&point, pointPtr, sizeof(Point), cudaMemcpyKind::cudaMemcpyDeviceToHost));
        if(i != 0)
          string << ",";
        string << "(" << point.position.x << "," << point.position.y << "," << point.position.z << ")";
      }
      string << "]";
    } else {
      switch(hostEntry.axis) {
        case Axis::X: string << "X("; break;
        case Axis::Y: string << "Y("; break;
        case Axis::Z: string << "Z("; break;
      }
      string << hostEntry.position << ")";
    }
  }
  
  return string.str();
}

splatting::KdTree::~KdTree() {
	for(KdTreeNode* node : m_nodes)
    cudaFree(node);
	cudaFree(m_root);
	cudaFree(m_buffer);
	cudaFree(m_points);
}