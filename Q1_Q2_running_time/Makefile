CXX = g++
CXXFLAGS = -std=c++17 -O3 -fopenmp
NOPRFLAGS = -std=c++17 -O3
BUILD_DIR = ../build/Q1_Q2_running_time
MAIN_NAIVE_SRC = ../src/main_naive.cpp
MAIN_OURS_SRC = ../src/main_ours.cpp
TARGETS = $(BUILD_DIR)/main_naive $(BUILD_DIR)/main_ours $(BUILD_DIR)/main_noPR

all: $(BUILD_DIR) $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/main_naive: $(MAIN_NAIVE_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/main_ours: $(MAIN_OURS_SRC) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/main_noPR: $(MAIN_OURS_SRC) | $(BUILD_DIR)
	$(CXX) $(NOPRFLAGS) -o $@ $<

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
