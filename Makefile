CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -fopenmp
SERIAL_FLAGS ?= -std=c++17 -O3
KHCORE_FLAGS ?= -std=c++11 -O3 -fopenmp

BUILD_DIR := build
Q1_BUILD := $(BUILD_DIR)/Q1_Q2_running_time
METRIC_BUILD := $(BUILD_DIR)/get_metric
INFLUENCE_BUILD := $(BUILD_DIR)/Q3_E1_influence
DENSE_BUILD := $(BUILD_DIR)/Q3_E2_dense_subgraph
LANDMARK_BUILD := $(BUILD_DIR)/Q3_E3_landmark
SCALABILITY_BUILD := $(BUILD_DIR)/Q4_scalability
HYPERPARAM_BUILD := $(BUILD_DIR)/Q5_hyperparam

.PHONY: all core approx metric-tools influence dense landmark scalability hyperparam \
	extract-data extract-precomputed smoke smoke-approx validate-archives validate-paper-artifact clean

all: core approx metric-tools influence dense landmark scalability hyperparam

core: $(Q1_BUILD)/main_naive $(Q1_BUILD)/main_ours $(Q1_BUILD)/main_noPR

approx:
	$(MAKE) -C ours_approx all

metric-tools: $(METRIC_BUILD)/main_ours $(METRIC_BUILD)/run_khcore

influence: $(INFLUENCE_BUILD)/influence_IC_each_node $(INFLUENCE_BUILD)/influence_SIR_each_node

dense: $(DENSE_BUILD)/main_ours $(DENSE_BUILD)/run_khcore

landmark: $(LANDMARK_BUILD)/compute_errors

scalability: $(SCALABILITY_BUILD)/bfs_traversal $(SCALABILITY_BUILD)/bfs_subgraph \
	$(SCALABILITY_BUILD)/main_naive $(SCALABILITY_BUILD)/main_ours

hyperparam: $(HYPERPARAM_BUILD)/main_ours

$(Q1_BUILD) $(METRIC_BUILD) $(INFLUENCE_BUILD) $(DENSE_BUILD) $(LANDMARK_BUILD) \
$(SCALABILITY_BUILD) $(HYPERPARAM_BUILD):
	mkdir -p $@

$(Q1_BUILD)/main_naive: src/main_naive.cpp | $(Q1_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(Q1_BUILD)/main_ours: src/main_ours.cpp | $(Q1_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(Q1_BUILD)/main_noPR: src/main_ours.cpp | $(Q1_BUILD)
	$(CXX) $(SERIAL_FLAGS) -o $@ $<

$(METRIC_BUILD)/main_ours: src/main_ours.cpp | $(METRIC_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(METRIC_BUILD)/run_khcore: src/KHCore.cpp src/KHCore.h | $(METRIC_BUILD)
	$(CXX) $(KHCORE_FLAGS) -o $@ src/KHCore.cpp

$(INFLUENCE_BUILD)/influence_IC_each_node: src/Q3_E1_influence/influence_IC_each_node.cpp | $(INFLUENCE_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(INFLUENCE_BUILD)/influence_SIR_each_node: src/Q3_E1_influence/influence_SIR_each_node.cpp | $(INFLUENCE_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(DENSE_BUILD)/main_ours: src/main_ours.cpp | $(DENSE_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(DENSE_BUILD)/run_khcore: src/KHCore.cpp src/KHCore.h | $(DENSE_BUILD)
	$(CXX) $(KHCORE_FLAGS) -o $@ src/KHCore.cpp

$(LANDMARK_BUILD)/compute_errors: src/Q3_E3_landmark/compute_errors.cpp | $(LANDMARK_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(SCALABILITY_BUILD)/bfs_traversal: src/Q4_scalability/bfs_traversal.cpp | $(SCALABILITY_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(SCALABILITY_BUILD)/bfs_subgraph: src/Q4_scalability/bfs_subgraph.cpp | $(SCALABILITY_BUILD)
	$(CXX) $(SERIAL_FLAGS) -o $@ $<

$(SCALABILITY_BUILD)/main_naive: src/main_naive.cpp | $(SCALABILITY_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(SCALABILITY_BUILD)/main_ours: src/main_ours.cpp | $(SCALABILITY_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(HYPERPARAM_BUILD)/main_ours: src/main_ours.cpp | $(HYPERPARAM_BUILD)
	$(CXX) $(CXXFLAGS) -o $@ $<

extract-data:
	tar -xzf data.tar.gz
	tar -xzf pokec_data.tar.gz

extract-precomputed:
	tar -xzf metric.tar.gz
	tar -xzf Q1_Q2_running_time/precomputed_coreness_results.tar.gz -C Q1_Q2_running_time
	tar -xzf Q3_E1_influence/precomputed_influence_simulation_results.tar.gz -C Q3_E1_influence

smoke: core
	bash tests/smoke.sh

smoke-approx: approx
	bash tests/approx_smoke.sh

validate-archives:
	bash tests/validate_archives.sh

validate-paper-artifact:
	python3 scripts/validate_paper_artifact.py
	python3 scripts/validate_camera_ready.py
	sha256sum -c paper/SHA256SUMS

clean:
	rm -rf $(BUILD_DIR) ours_approx/build

.PHONY: truncation smoke-truncation
all: truncation
truncation: build/truncated
build/truncated: src/truncated.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -o $@ $<
smoke-truncation: truncation
	$(CXX) $(SERIAL_FLAGS) tests/truncation_reference.cpp -o build/truncation_reference
	OMP_NUM_THREADS=2 python3 tests/test_truncation.py

.PHONY: validate
validate: smoke smoke-approx smoke-truncation validate-paper-artifact

.PHONY: smoke-sensitivity
smoke-sensitivity:
	OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python3 tests/sensitivity_smoke.py
