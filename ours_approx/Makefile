CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -fopenmp

BENCH_DIR := $(CURDIR)
REPO_ROOT := $(abspath $(BENCH_DIR)/..)
SRC_DIR := $(REPO_ROOT)/src
BUILD_DIR := $(BENCH_DIR)/build

TARGETS := \
	$(BUILD_DIR)/main_naive \
	$(BUILD_DIR)/main_ours \
	$(BUILD_DIR)/main_ours_approx \
	$(BUILD_DIR)/main_naive_approx

all: $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/main_naive: $(SRC_DIR)/main_naive.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/main_ours: $(SRC_DIR)/main_ours.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/main_ours_approx: $(SRC_DIR)/main_ours_approx.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/main_naive_approx: $(SRC_DIR)/main_naive_approx.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
