CXX = g++
CXXFLAGS = -std=c++17 -O3 -fopenmp
SRC_DIR = ../src/Q3_E1_influence
BUILD_DIR = ../build/Q3_E1_influence
TARGETS = $(BUILD_DIR)/influence_IC_each_node $(BUILD_DIR)/influence_SIR_each_node

all: $(BUILD_DIR) $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/influence_IC_each_node: $(SRC_DIR)/influence_IC_each_node.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BUILD_DIR)/influence_SIR_each_node: $(SRC_DIR)/influence_SIR_each_node.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean
