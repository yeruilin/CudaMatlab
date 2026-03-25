# 第一步，定义项目名称
project(TestCUFFT)
#第二步：给出CMake的版本
cmake_minimum_required(VERSION 3.24)

#第三步：设置变量，往往是需要添加到最后include，lib等文件中的路径变量，或者编译变量和选项
# 配置cuda和nvcc flags
SET(CUDA_NVCC_FLAGS -gencode arch=compute_61,code=sm_61, -std=c++17;-G;-g)
SET(CUDA_DIR "D:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.7")
find_package(CUDA REQUIRED)
LINK_DIRECTORIES(${CUDA_DIR}/lib/x64)
MESSAGE(STATUS ${CUDA_INCLUDE_DIRS})

# 配置matlab外部包
INCLUDE_DIRECTORIES("D:/Program Files/MATLAB/R2019b/extern/include")
LINK_DIRECTORIES("D:/Program Files/MATLAB/R2019b/extern/lib/win64/microsoft")
LINK_DIRECTORIES("D:/Program Files/MATLAB/R2019b/extern/lib/win64/mingw64")

# 配置openmp
find_package(OpenMP REQUIRED)

# 第六步：添加项目文件，有时候也可以用add_library或者add_execuble，也可以先用file进行搜索 
FILE(GLOB_RECURSE CURRENT_HEADERS  ${PROJECT_SOURCE_DIR}/src/*.h ${PROJECT_SOURCE_DIR}/src/*.inl ${PROJECT_SOURCE_DIR}/src/*.cuh)
FILE(GLOB CURRENT_SOURCES  ${PROJECT_SOURCE_DIR}/src/*.cpp ${PROJECT_SOURCE_DIR}/src/*.cu)
source_group("Include" FILES ${CURRENT_HEADERS}) 
source_group("Source" FILES ${CURRENT_SOURCES}) 

CUDA_ADD_EXECUTABLE(${PROJECT_NAME} ${CURRENT_HEADERS} ${CURRENT_SOURCES})

# 进行静态库链接
TARGET_LINK_LIBRARIES(${PROJECT_NAME} libmat.lib libmx.lib libmex.lib libeng.lib)#配置matlab外部包
TARGET_LINK_LIBRARIES(${PROJECT_NAME} cufft cublas)#链接cufft,cublas
TARGET_LINK_LIBRARIES(${PROJECT_NAME} OpenMP::OpenMP_CXX)#连接openmp