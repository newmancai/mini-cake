#pragma once
#include <cuda_runtime.h>
#include <climits>
#include <cfloat>
struct alignas(8) Pair { int key; float value; };
struct Plan { int team,block,vector,ilp,cut,heavy,chunk,order,packed; };
struct View {
 const int* offset; const float* x; Pair* y;
 const int* shortIds; int small;
 const int4* task; int large;
 Pair* temp; const int* owners; int partials; const int* merged; int merges;
};
using Launch=void(*)(View,cudaStream_t);
using Params=Plan(*)();
