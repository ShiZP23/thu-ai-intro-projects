CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra

.PHONY: all clean

all: build/Strategy.o build/Judge.o

build:
	mkdir -p build

build/Strategy.o: src/Strategy.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

build/Judge.o: src/Judge.cpp | build
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

clean:
	rm -rf build
