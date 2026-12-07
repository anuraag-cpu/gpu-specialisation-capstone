# ---------------------------------------------------------------------------
#  GPU Specialization Capstone Project
#  Build:  make          Run: ./run.sh          Clean: make clean
#  Unusual CUDA location:        make CUDA_PATH=/opt/cuda
#  Older nvcc rejects gencode:   make GENCODE=
# ---------------------------------------------------------------------------

CUDA_PATH ?= /usr/local/cuda
NVCC      ?= $(shell command -v nvcc 2>/dev/null || echo $(CUDA_PATH)/bin/nvcc)

TARGET := bin/gpuCapstone
SRCS   := src/main.cu
HDRS   := src/pgm.h

GENCODE ?= -gencode arch=compute_60,code=sm_60 \
           -gencode arch=compute_70,code=sm_70 \
           -gencode arch=compute_75,code=sm_75 \
           -gencode arch=compute_80,code=sm_80 \
           -gencode arch=compute_80,code=compute_80

NVCCFLAGS := -O3 -std=c++14 $(GENCODE) -I$(CUDA_PATH)/include -Isrc
LDFLAGS   := -L$(CUDA_PATH)/lib64
# NPP (box filter), cuFFT (spectral filter), cudart. Thrust is header-only.
LIBS      := -lnppc -lnppial -lnppicc -lnppidei -lnppif -lnppig -lnppim \
             -lnppist -lnppisu -lnppitc -lcufft -lcudart

.PHONY: all clean run data dirs

all: $(TARGET)

dirs:
	@mkdir -p bin data/input data/output results

$(TARGET): $(SRCS) $(HDRS) | dirs
	$(NVCC) $(NVCCFLAGS) -o $@ $(SRCS) $(LDFLAGS) $(LIBS)
	@echo "Built $@"

data:
	python3 tools/prepare_data.py --synth 400 --out data/input

run: all
	./run.sh

clean:
	rm -f $(TARGET)
	@echo "Cleaned binaries (results/ and data/output/ left untouched)"
