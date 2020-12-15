#include "kdtree.h"

#include <iostream>
#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

#include "utils.h"

/*__global__ void dbg(splatting::KdTreeNode* current) {
	printf("[DBG] (%d): ", current->pointCount);
	for(uint32_t i = 0; i < current->pointCount; i++)
		printf("(%.2f, %.2f, %.2f) ", current->points[i]->position.x, current->points[i]->position.y, current->points[i]->position.z);
	printf("\n");
}*/

__global__ void initBufferKernel(splatting::Point** buffer, splatting::Point* points, uint32_t pointCount) {
	uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
	if(idx < pointCount)
		buffer[idx] = &points[idx];
}

__global__ void buildTreeKernel(splatting::KdTreeNode* current, float median, uint32_t lowerPointCount, splatting::KdTreeAxis axis, splatting::KdTreeNode* left, splatting::KdTreeNode* right) {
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
		right->axis = splatting::KdTreeAxis::X;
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
	splatting::KdTreeAxis axis;

	void setAxis(splatting::KdTreeAxis axis) {
		this->axis = axis;
	}

	__host__ __device__ bool operator() (splatting::Point* a, splatting::Point* b) { 
		switch(axis) {
			case splatting::KdTreeAxis::X: return a->position.x < b->position.x; 
			case splatting::KdTreeAxis::Y: return a->position.y < b->position.y; 
			case splatting::KdTreeAxis::Z: return a->position.z < b->position.z;
			default: return true;
		}
	} 
} comparator;

splatting::KdTree::KdTree(std::vector<splatting::Point> points, uint32_t maxDepth) : m_nodeCount(0) {
	//Copy points to device
	size_t bufferSize = points.size()*sizeof(Point);
	checkCudaErrors(cudaMalloc(&m_points, bufferSize));
	checkCudaErrors(cudaMemcpy(m_points, points.data(), bufferSize, cudaMemcpyKind::cudaMemcpyHostToDevice));

	//Create buffer of pointers to points on device, 
	bufferSize = points.size()*sizeof(Point*);
	checkCudaErrors(cudaMalloc(&m_buffer, bufferSize));
	//Initialize buffer
	size_t blockSize = (size_t)ceilf(points.size()/32.0f);
	dim3 gridDim(blockSize, 1, 1);
	dim3 blockDim(32, 1, 1);
	initBufferKernel<<<gridDim, blockDim>>>(m_buffer, m_points, points.size());

	//Initialize tree root on device
	KdTreeNode root = { true, KdTreeAxis::X, 0.0f, nullptr, nullptr, nullptr, m_buffer, static_cast<uint32_t>(points.size()) };
	checkCudaErrors(cudaMalloc(&m_root, sizeof(KdTreeNode)));
	checkCudaErrors(cudaMemcpy(m_root, &root, sizeof(KdTreeNode), cudaMemcpyKind::cudaMemcpyHostToDevice));

	//Initialize node buffer
	m_nodes = new KdTreeNode*[1024];

	//Create tree
	buildTree(m_root, 0, maxDepth, KdTreeAxis::X);
}

void splatting::KdTree::buildTree(KdTreeNode* current, uint32_t depth, uint32_t maxDepth, KdTreeAxis axis) {
	if(depth >= maxDepth)
		return;
	//printf("buildTree %d:\n", depth);

	//Get information from device
	KdTreeNode* hostEntry = new KdTreeNode();
	checkCudaErrors(cudaMemcpy(hostEntry, current, sizeof(KdTreeNode), cudaMemcpyKind::cudaMemcpyDeviceToHost));

	//Sort
	thrust::device_ptr<Point*> dev_ptr = thrust::device_pointer_cast(hostEntry->points);
	comparator.setAxis(axis);
	thrust::sort(dev_ptr, dev_ptr+hostEntry->pointCount, comparator);
	//dbg<<<dim3(1,1,1), dim3(1,1,1)>>>(current);

	//Get median
	Point* median1Ptr;
	Point* median2Ptr;
	checkCudaErrors(cudaMemcpy(&median1Ptr, hostEntry->points+hostEntry->pointCount/2-(hostEntry->pointCount%2==0?1:0), sizeof(Point*), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(&median2Ptr, hostEntry->points+hostEntry->pointCount/2, sizeof(Point*), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	Point median1;
	Point median2;
	checkCudaErrors(cudaMemcpy(&median1, median1Ptr, sizeof(Point), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	checkCudaErrors(cudaMemcpy(&median2, median2Ptr, sizeof(Point), cudaMemcpyKind::cudaMemcpyDeviceToHost));
	float median = 0.0f;
	switch(axis) {
		case KdTreeAxis::X: median = (median1.position.x+median2.position.x)/2.0f; break;
		case KdTreeAxis::Y: median = (median1.position.y+median2.position.y)/2.0f; break;
		case KdTreeAxis::Z: median = (median1.position.z+median2.position.z)/2.0f; break;
	}
	//printf("%.2f\n\n", median);

	//Extend tree
	KdTreeNode* left = m_nodes[m_nodeCount];
	KdTreeNode* right = m_nodes[m_nodeCount+1];
	m_nodeCount += 2;
	checkCudaErrors(cudaMalloc(&left, sizeof(KdTreeNode)));
	checkCudaErrors(cudaMalloc(&right, sizeof(KdTreeNode)));
	buildTreeKernel<<<dim3(1,1,1), dim3(1,1,1)>>>(current, median, hostEntry->pointCount/2, axis, left, right);

	//Delete information
	delete hostEntry;

	//Recursion
	buildTree(left, depth+1, maxDepth, static_cast<KdTreeAxis>((axis+1)%3));
	buildTree(right, depth+1, maxDepth, static_cast<KdTreeAxis>((axis+1)%3));
}

splatting::Point* splatting::KdTree::getPoints() {
	return m_points;
}

splatting::KdTreeNode* splatting::KdTree::getRoot() {
	return m_root;
}

splatting::KdTree::~KdTree() {
	for(uint32_t i = 0; i < m_nodeCount; i++)
		cudaFree(m_nodes[i]);
	delete[] m_nodes;
	cudaFree(m_root);
	cudaFree(m_buffer);
	cudaFree(m_points);
}