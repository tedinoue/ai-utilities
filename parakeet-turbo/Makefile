NVCC ?= nvcc
ARCH ?= native
CXXFLAGS := -O3 -std=c++17 -arch=$(ARCH) -Xcompiler -O3,-Wall
LDFLAGS := -lcublas -lcufft

all: parakeet-turbo

parakeet-turbo: main.cu parakeet_kernels.cuh ptb_loader.hpp wav_io.hpp
	$(NVCC) $(CXXFLAGS) main.cu -o parakeet-turbo $(LDFLAGS)

clean:
	rm -f parakeet-turbo
