NVCC := nvcc

# Auto-detect local NVIDIA GPU compute capability via nvidia-smi (requires sm_89+ for FP8 Tensor Cores).
# Override with: make ARCH=sm_89  |  make ARCH=sm_90  |  make ARCH=sm_120  |  make ARCH=sm_121  |  make ARCH=all
DETECTED_SM := $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.')

ifeq ($(ARCH),all)
  GENCODE := \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_121,code=sm_121
else ifneq ($(ARCH),)
  SM_NUM := $(subst sm_,,$(ARCH))
  GENCODE := -gencode arch=compute_$(SM_NUM),code=sm_$(SM_NUM)
else ifneq ($(DETECTED_SM),)
  GENCODE := -gencode arch=compute_$(DETECTED_SM),code=sm_$(DETECTED_SM)
else
  GENCODE := \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_120,code=sm_120
endif

CXXFLAGS := -O3 --use_fast_math -std=c++17 -Xcompiler -fPIC -lineinfo
LDFLAGS  := -shared -lcudart

all: libace_turbo.so

libace_turbo.so: ace_turbo_cuda.cu
	$(NVCC) $(GENCODE) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f libace_turbo.so

.PHONY: all clean
