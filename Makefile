CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=fast

# Use every instruction this CPU has, and all its cores.
ifeq ($(shell uname),Darwin)
  CXXFLAGS += -mcpu=native -Wno-unknown-pragmas
  # Apple's compiler needs a separate library for threads: brew install libomp
  LIBOMP := $(wildcard /opt/homebrew/opt/libomp)
  ifneq ($(LIBOMP),)
    CXXFLAGS += -Xpreprocessor -fopenmp -I$(LIBOMP)/include
    LDFLAGS  += -L$(LIBOMP)/lib -lomp
  endif
else
  CXXFLAGS += -march=native -fopenmp
endif

HEADERS := $(wildcard src/*.h)

.PHONY: cpu check clean
cpu: build/engine_cpu build/bandwidth_cpu

build/%: src/%.cpp $(HEADERS) Makefile
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

check: cpu
	python -m pytest -q

clean:
	rm -rf build
