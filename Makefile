CXX      := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror -Iinclude

.PHONY: all demo test bench clean

all: build/chronavec

build/chronavec: src/main.cpp include/chronavec/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp -o build/chronavec

build/test_chronavec: tests/test_chronavec.cpp include/chronavec/*.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) tests/test_chronavec.cpp -o build/test_chronavec

demo: build/chronavec
	./build/chronavec demo

test: build/test_chronavec
	./build/test_chronavec

bench: build/chronavec
	./build/chronavec bench benchmarks/latest_results.csv

clean:
	rm -rf build benchmarks/latest_results.csv /tmp/chronavec_test.cwal
