CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra

.PHONY: all preprocess-macos clean

all: bin/pinyin-ime

bin:
	mkdir -p bin

bin/pinyin-ime: src/main.cpp | bin
	$(CXX) $(CXXFLAGS) $< -o $@

preprocess-macos: bin
	$(CXX) $(CXXFLAGS) src/preprocess.cpp -o bin/preprocess -liconv

clean:
	rm -rf bin
