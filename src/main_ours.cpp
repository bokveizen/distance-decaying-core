#include <bits/stdc++.h>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <vector>

// Check if OpenMP is available
#ifdef _OPENMP
#include <omp.h>
#define HAVE_OPENMP 1
#else
// Provide stubs for OpenMP functions
#define HAVE_OPENMP 0
inline int omp_get_max_threads() { return 1; }
inline int omp_get_thread_num() { return 0; }
#endif

const int TH_OPENMP_SLOW = 20;
const int TH_OPENMP_FAST = 20;

// For memory tracking
#include <sys/resource.h>

using namespace std;

// Function to get current memory usage in MB
double getCurrentMemoryUsage() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    // Convert from KB to MB
    return usage.ru_maxrss / 1024.0;
}

// Function to print memory usage with a label
void printMemoryUsage(const string &label) {
    cout << label << ": " << fixed << setprecision(2) << getCurrentMemoryUsage() << " MB" << endl;
}

struct Graph {
    int n;
    vector<unordered_set<int>> adj;
    Graph(int _n) : n(_n) {
        // Explicitly resize the adjacency list vector
        adj.resize(_n);
    }

    // Default constructor
    Graph() : n(0) {}

    void addEdge(int u, int v) {
        // Safety check to prevent out of bounds access
        if (u >= 0 && u < n && v >= 0 && v < n) {
            adj[u].insert(v);
            adj[v].insert(u);
        }
    }
};

// make the graph global
Graph G;
vector<double> centrality;
unordered_set<int> remaining;
const int INF_INT = numeric_limits<int>::max(); // Prevent overflow in distance calculations
int MAX_CACHE_SIZE = 100;

vector<double> discount_cache; // Vector for O(1) lookup when max distance is known
string discount_type = "poly";
double discount_param = 1.0;
int dist_max = INF_INT;

const int MAX_GF_H = 10;
vector<int> cnt_gfs;
bool enable_global_filters = true;
bool enable_local_filters = true;
bool enable_fallback_batch = true;
bool runtime_breakdown_enabled = false;

struct RuntimeStats {
    vector<long long> gf_affected_nodes;
    vector<long long> gf_layer_nodes_checked;
    vector<long long> gf_local_nodes;
    vector<long long> gf_remaining_nodes;
    vector<long long> lf_fast_nodes;
    long long lf_local_nodes = 0;
    long long lf_classified_nodes = 0;
    long long node_removal_invocations = 0;
    long long lf_path_invocations = 0;
    long long lf_slow_nodes = 0;
    long long fallback_count = 0;
    long long fallback_removed_nodes = 0;
    long long fallback_recomputed_nodes = 0;
    long long early_stop_count = 0;
    long long early_stopping_skipped_nodes = 0;
    chrono::microseconds incremental_node_removal_time{0};
    chrono::microseconds gf_total_time{0};
    vector<chrono::microseconds> gf_round_time;
    chrono::microseconds lf_total_time{0};
    chrono::microseconds lf_round_time{0};
    chrono::microseconds nr_source_bfs_levels_time{0};
    chrono::microseconds nr_setup_time{0};
    chrono::microseconds nr_graph_clone_remove_time{0};
    chrono::microseconds nr_graph_commit_move_time{0};
    chrono::microseconds gf_1hop_check_time{0};
    chrono::microseconds gf_1hop_update_time{0};
    chrono::microseconds gf_multihop_check_time{0};
    chrono::microseconds gf_multihop_local_refresh_time{0};
    chrono::microseconds gf_multihop_remaining_update_time{0};
    chrono::microseconds lf_setup_time{0};
    chrono::microseconds lf_local_node_refresh_time{0};
    chrono::microseconds lf_remaining_prepare_time{0};
    chrono::microseconds lf_classification_time{0};
    chrono::microseconds lf_fast_update_time{0};
    chrono::microseconds lf_slow_recompute_time{0};
    chrono::microseconds fallback_batch_remove_time{0};
    chrono::microseconds fallback_recompute_time{0};
    chrono::microseconds fallback_round_time{0};
    chrono::microseconds early_stop_round_time{0};
};

RuntimeStats runtime_stats;

double microsToMillis(chrono::microseconds duration) {
    return duration.count() / 1000.0;
}

void printBreakdownMs(const string &metric, chrono::microseconds duration) {
    cout << "BREAKDOWN_MS " << metric << " " << fixed << setprecision(6)
         << microsToMillis(duration) << endl;
}

void printBreakdownCount(const string &metric, long long value) {
    cout << "BREAKDOWN_COUNT " << metric << " " << value << endl;
}

void resetRuntimeStats(int k_global, int k_local) {
    runtime_stats = RuntimeStats{};
    runtime_stats.gf_affected_nodes.assign(k_global + 1, 0);
    runtime_stats.gf_layer_nodes_checked.assign(k_global + 1, 0);
    runtime_stats.gf_local_nodes.assign(k_global + 1, 0);
    runtime_stats.gf_remaining_nodes.assign(k_global + 1, 0);
    runtime_stats.gf_round_time.assign(k_global + 1, chrono::microseconds(0));
    runtime_stats.lf_fast_nodes.assign(k_local + 1, 0);
}

void printRuntimeBreakdownSummary(chrono::microseconds total_runtime,
                                  chrono::microseconds initial_centrality_duration,
                                  int k_global,
                                  int k_local) {
    const chrono::microseconds accounted_runtime =
        initial_centrality_duration +
        runtime_stats.incremental_node_removal_time +
        runtime_stats.fallback_batch_remove_time +
        runtime_stats.fallback_recompute_time;
    const chrono::microseconds residual_runtime =
        total_runtime > accounted_runtime ? total_runtime - accounted_runtime : chrono::microseconds(0);
    const double total_runtime_ms = microsToMillis(total_runtime);
    const auto share_percent = [total_runtime_ms](chrono::microseconds part) {
        return total_runtime_ms == 0.0 ? 0.0 : 100.0 * microsToMillis(part) / total_runtime_ms;
    };

    cout << "Time used for incremental node removal updates: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.incremental_node_removal_time) << " milliseconds" << endl;
    cout << "Time used for from-scratch fallback batch removal: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.fallback_batch_remove_time) << " milliseconds" << endl;
    cout << "Time used for from-scratch fallback recomputation: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.fallback_recompute_time) << " milliseconds" << endl;
    cout << "Nested local-filter neighborhood refresh: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_local_node_refresh_time) << " milliseconds" << endl;
    cout << "Nested local-filter fast updates: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_fast_update_time) << " milliseconds" << endl;
    cout << "Nested local-filter slow recomputation: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_slow_recompute_time) << " milliseconds" << endl;
    cout << "Time used for bookkeeping/other: " << fixed << setprecision(3)
         << microsToMillis(residual_runtime) << " milliseconds" << endl;

    const chrono::microseconds incremental_accounted =
        runtime_stats.nr_source_bfs_levels_time +
        runtime_stats.nr_setup_time +
        runtime_stats.nr_graph_clone_remove_time +
        runtime_stats.nr_graph_commit_move_time +
        runtime_stats.gf_1hop_check_time +
        runtime_stats.gf_1hop_update_time +
        runtime_stats.gf_multihop_check_time +
        runtime_stats.gf_multihop_local_refresh_time +
        runtime_stats.gf_multihop_remaining_update_time +
        runtime_stats.lf_setup_time +
        runtime_stats.lf_local_node_refresh_time +
        runtime_stats.lf_remaining_prepare_time +
        runtime_stats.lf_classification_time +
        runtime_stats.lf_fast_update_time +
        runtime_stats.lf_slow_recompute_time;
    const chrono::microseconds incremental_residual =
        runtime_stats.incremental_node_removal_time > incremental_accounted
            ? runtime_stats.incremental_node_removal_time - incremental_accounted
            : chrono::microseconds(0);
    const double incremental_total_ms = microsToMillis(runtime_stats.incremental_node_removal_time);
    const auto incremental_share = [incremental_total_ms](chrono::microseconds part) {
        return incremental_total_ms == 0.0 ? 0.0 : 100.0 * microsToMillis(part) / incremental_total_ms;
    };

    cout << "Detailed incremental source BFS/levels: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.nr_source_bfs_levels_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.nr_source_bfs_levels_time)
         << "% of incremental)" << endl;
    cout << "Detailed incremental setup/copies: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.nr_setup_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.nr_setup_time)
         << "% of incremental)" << endl;
    cout << "Detailed incremental graph clone/remove: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.nr_graph_clone_remove_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.nr_graph_clone_remove_time)
         << "% of incremental)" << endl;
    cout << "Detailed incremental graph commit/move: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.nr_graph_commit_move_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.nr_graph_commit_move_time)
         << "% of incremental)" << endl;
    cout << "Detailed GF 1-hop checks: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.gf_1hop_check_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.gf_1hop_check_time)
         << "% of incremental)" << endl;
    cout << "Detailed GF 1-hop updates: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.gf_1hop_update_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.gf_1hop_update_time)
         << "% of incremental)" << endl;
    if (k_global >= 1) {
        cout << "Round time GF 1-hop: " << fixed << setprecision(3)
             << microsToMillis(runtime_stats.gf_round_time[1]) << " milliseconds"
             << " (" << share_percent(runtime_stats.gf_round_time[1])
             << "% of runtime)" << endl;
    }
    cout << "Detailed GF multi-hop checks: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.gf_multihop_check_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.gf_multihop_check_time)
         << "% of incremental)" << endl;
    cout << "Detailed GF multi-hop local refresh: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.gf_multihop_local_refresh_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.gf_multihop_local_refresh_time)
         << "% of incremental)" << endl;
    cout << "Detailed GF multi-hop remaining updates: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.gf_multihop_remaining_update_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.gf_multihop_remaining_update_time)
         << "% of incremental)" << endl;
    chrono::microseconds gf_multihop_round_time{0};
    for (int h = 2; h <= k_global; ++h) {
        gf_multihop_round_time += runtime_stats.gf_round_time[h];
        cout << "Round time GF " << h << "-hop: " << fixed << setprecision(3)
             << microsToMillis(runtime_stats.gf_round_time[h]) << " milliseconds"
             << " (" << share_percent(runtime_stats.gf_round_time[h])
             << "% of runtime)" << endl;
    }
    cout << "Round time GF multi-hop: " << fixed << setprecision(3)
         << microsToMillis(gf_multihop_round_time) << " milliseconds"
         << " (" << share_percent(gf_multihop_round_time)
         << "% of runtime)" << endl;
    cout << "Detailed LF setup: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_setup_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.lf_setup_time)
         << "% of incremental)" << endl;
    cout << "Detailed LF local-node refresh: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_local_node_refresh_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.lf_local_node_refresh_time)
         << "% of incremental)" << endl;
    cout << "Detailed LF remaining-set prepare: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_remaining_prepare_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.lf_remaining_prepare_time)
         << "% of incremental)" << endl;
    cout << "Detailed LF classification: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_classification_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.lf_classification_time)
         << "% of incremental)" << endl;
    cout << "Detailed LF fast updates: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_fast_update_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.lf_fast_update_time)
         << "% of incremental)" << endl;
    cout << "Detailed LF slow recomputation: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_slow_recompute_time) << " milliseconds"
         << " (" << incremental_share(runtime_stats.lf_slow_recompute_time)
         << "% of incremental)" << endl;
    cout << "Round time LF path: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.lf_round_time) << " milliseconds"
         << " (" << share_percent(runtime_stats.lf_round_time)
         << "% of runtime)" << endl;
    cout << "Round time fallback batches: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.fallback_round_time) << " milliseconds"
         << " (" << share_percent(runtime_stats.fallback_round_time)
         << "% of runtime)" << endl;
    cout << "Round time early stop: " << fixed << setprecision(3)
         << microsToMillis(runtime_stats.early_stop_round_time) << " milliseconds"
         << " (" << share_percent(runtime_stats.early_stop_round_time)
         << "% of runtime)" << endl;
    const chrono::microseconds fallback_plus_early_round_time =
        runtime_stats.fallback_round_time + runtime_stats.early_stop_round_time;
    cout << "Round time fallback plus early stop: " << fixed << setprecision(3)
         << microsToMillis(fallback_plus_early_round_time) << " milliseconds"
         << " (" << share_percent(fallback_plus_early_round_time)
         << "% of runtime)" << endl;
    cout << "Detailed incremental residual: " << fixed << setprecision(3)
         << microsToMillis(incremental_residual) << " milliseconds"
         << " (" << incremental_share(incremental_residual)
         << "% of incremental)" << endl;

    cout << "Runtime share initial centrality: " << fixed << setprecision(3)
         << share_percent(initial_centrality_duration) << "%" << endl;
    cout << "Runtime share incremental node removal: " << fixed << setprecision(3)
         << share_percent(runtime_stats.incremental_node_removal_time) << "%" << endl;
    cout << "Runtime share from-scratch fallback batch removal: " << fixed << setprecision(3)
         << share_percent(runtime_stats.fallback_batch_remove_time) << "%" << endl;
    cout << "Runtime share from-scratch fallback recomputation: " << fixed << setprecision(3)
         << share_percent(runtime_stats.fallback_recompute_time) << "%" << endl;
    cout << "Runtime share bookkeeping/other: " << fixed << setprecision(3)
         << share_percent(residual_runtime) << "%" << endl;

    cout << "Incremental nodeRemoval invocations: " << runtime_stats.node_removal_invocations << endl;
    cout << "Local-filter path invocations: " << runtime_stats.lf_path_invocations << endl;
    for (int h = 1; h <= k_global; ++h) {
        cout << "Global filter layer nodes checked at " << h << "-hop: "
             << runtime_stats.gf_layer_nodes_checked[h] << endl;
        cout << "Global filter affected nodes at " << h << "-hop: "
             << runtime_stats.gf_affected_nodes[h] << endl;
        if (h >= 2) {
            cout << "Global filter local nodes refreshed at " << h << "-hop: "
                 << runtime_stats.gf_local_nodes[h] << endl;
            cout << "Global filter remaining nodes updated at " << h << "-hop: "
                 << runtime_stats.gf_remaining_nodes[h] << endl;
        }
    }
    for (int h = 1; h <= k_local; ++h) {
        cout << "Local filter fast nodes at " << h << "-hop: "
             << runtime_stats.lf_fast_nodes[h] << endl;
    }
    cout << "Local filter local nodes refreshed: " << runtime_stats.lf_local_nodes << endl;
    cout << "Local filter candidate nodes classified: " << runtime_stats.lf_classified_nodes << endl;
    cout << "Local filter slow nodes: " << runtime_stats.lf_slow_nodes << endl;
    cout << "From-scratch fallback count: " << runtime_stats.fallback_count << endl;
    cout << "From-scratch fallback removed nodes: " << runtime_stats.fallback_removed_nodes << endl;
    cout << "From-scratch fallback recomputed nodes: " << runtime_stats.fallback_recomputed_nodes << endl;
    cout << "Early stopping count: " << runtime_stats.early_stop_count << endl;
    cout << "Early stopping skipped nodes: " << runtime_stats.early_stopping_skipped_nodes << endl;

    printBreakdownMs("initial_centrality", initial_centrality_duration);
    printBreakdownMs("incremental_node_removal", runtime_stats.incremental_node_removal_time);
    printBreakdownMs("fallback_batch_removal", runtime_stats.fallback_batch_remove_time);
    printBreakdownMs("fallback_recomputation", runtime_stats.fallback_recompute_time);
    printBreakdownMs("bookkeeping_other", residual_runtime);
    printBreakdownMs("nr_source_bfs_levels", runtime_stats.nr_source_bfs_levels_time);
    printBreakdownMs("nr_setup_copies", runtime_stats.nr_setup_time);
    printBreakdownMs("nr_graph_clone_remove", runtime_stats.nr_graph_clone_remove_time);
    printBreakdownMs("nr_graph_commit_move", runtime_stats.nr_graph_commit_move_time);
    printBreakdownMs("gf_1hop_checks", runtime_stats.gf_1hop_check_time);
    printBreakdownMs("gf_1hop_updates", runtime_stats.gf_1hop_update_time);
    if (k_global >= 1) {
        printBreakdownMs("gf_1hop_round", runtime_stats.gf_round_time[1]);
    }
    printBreakdownMs("gf_multihop_checks", runtime_stats.gf_multihop_check_time);
    printBreakdownMs("gf_multihop_local_refresh", runtime_stats.gf_multihop_local_refresh_time);
    printBreakdownMs("gf_multihop_remaining_updates", runtime_stats.gf_multihop_remaining_update_time);
    printBreakdownMs("gf_multihop_round", gf_multihop_round_time);
    for (int h = 2; h <= k_global; ++h) {
        printBreakdownMs("gf_" + to_string(h) + "hop_round", runtime_stats.gf_round_time[h]);
    }
    printBreakdownMs("lf_setup", runtime_stats.lf_setup_time);
    printBreakdownMs("lf_local_node_refresh", runtime_stats.lf_local_node_refresh_time);
    printBreakdownMs("lf_remaining_set_prepare", runtime_stats.lf_remaining_prepare_time);
    printBreakdownMs("lf_classification", runtime_stats.lf_classification_time);
    printBreakdownMs("lf_fast_updates", runtime_stats.lf_fast_update_time);
    printBreakdownMs("lf_slow_recomputation", runtime_stats.lf_slow_recompute_time);
    printBreakdownMs("lf_round", runtime_stats.lf_round_time);
    printBreakdownMs("fallback_round", runtime_stats.fallback_round_time);
    printBreakdownMs("early_stop_round", runtime_stats.early_stop_round_time);
    printBreakdownMs("fallback_plus_early_round", fallback_plus_early_round_time);
    printBreakdownMs("incremental_residual", incremental_residual);
    printBreakdownCount("incremental_node_removal_invocations", runtime_stats.node_removal_invocations);
    printBreakdownCount("local_filter_path_invocations", runtime_stats.lf_path_invocations);
    for (int h = 1; h <= k_global; ++h) {
        printBreakdownCount("gf_layer_nodes_checked_" + to_string(h) + "hop",
                            runtime_stats.gf_layer_nodes_checked[h]);
        printBreakdownCount("gf_affected_nodes_" + to_string(h) + "hop",
                            runtime_stats.gf_affected_nodes[h]);
        if (h >= 2) {
            printBreakdownCount("gf_local_nodes_refreshed_" + to_string(h) + "hop",
                                runtime_stats.gf_local_nodes[h]);
            printBreakdownCount("gf_remaining_nodes_updated_" + to_string(h) + "hop",
                                runtime_stats.gf_remaining_nodes[h]);
        }
    }
    for (int h = 1; h <= k_local; ++h) {
        printBreakdownCount("lf_fast_nodes_" + to_string(h) + "hop",
                            runtime_stats.lf_fast_nodes[h]);
    }
    printBreakdownCount("lf_local_nodes_refreshed", runtime_stats.lf_local_nodes);
    printBreakdownCount("lf_candidate_nodes_classified", runtime_stats.lf_classified_nodes);
    printBreakdownCount("lf_slow_nodes", runtime_stats.lf_slow_nodes);
    printBreakdownCount("fallback_count", runtime_stats.fallback_count);
    printBreakdownCount("fallback_removed_nodes", runtime_stats.fallback_removed_nodes);
    printBreakdownCount("fallback_recomputed_nodes", runtime_stats.fallback_recomputed_nodes);
    printBreakdownCount("early_stop_count", runtime_stats.early_stop_count);
    printBreakdownCount("early_stopping_skipped_nodes", runtime_stats.early_stopping_skipped_nodes);
}

void init_cache() {
    // use cache size of min(dist_max, MAX_CACHE_SIZE)
    int cache_size = min(dist_max, MAX_CACHE_SIZE);

    discount_cache.resize(cache_size);

    for (int i = 1; i < cache_size; ++i) {
        if (discount_type == "poly") {
            discount_cache[i] = 1.0 / pow(i, discount_param); // poly(i) = 1/i^discount_param
        } else if (discount_type == "exp") {
            discount_cache[i] = 1.0 / pow(discount_param, i - 1); // exp(i) = 1/discount_param^(i-1)
        } else {
            cerr << "Error: Invalid discount type: " << discount_type << endl;
            assert(false);
        }
    }
}

inline double compute_discount_uncached(int dist_uv) {
    if (discount_type == "poly") {
        return 1.0 / pow(dist_uv, discount_param); // poly(i) = 1/i^discount_param
    }
    if (discount_type == "exp") {
        return 1.0 / pow(discount_param, dist_uv - 1); // exp(i) = 1/discount_param^(i-1)
    }

    cerr << "Error: Invalid discount type: " << discount_type << endl;
    assert(false);
}

double get_discount(int dist_uv) {
    if (dist_uv < 0) {
        cerr << "Error: Invalid distance value: " << dist_uv << endl;
        assert(false);
    }

    if (dist_uv == 0) {
        return 1.0; // No discount for distance 0 (self)
    }

    if (dist_uv == INF_INT) {
        return 0;
    }

    // Try vector cache first if available and in range
    if (dist_uv < discount_cache.size()) {
        return discount_cache[dist_uv];
    }

    // Outside the vector cache, compute directly so parallel regions stay thread-safe.
    return compute_discount_uncached(dist_uv);
}

// Function to compute distances from a single source node using BFS
vector<int> computeDistancesFromSource(const Graph &G, int source) {
    int n = G.n;
    vector<int> distances(n, INF_INT);
    queue<int> q;

    distances[source] = 0;
    q.push(source);

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        for (const auto v : G.adj[u]) {
            if (distances[v] == INF_INT) {
                distances[v] = distances[u] + 1;
                q.push(v);
            }
        }
    }

    return distances;
}

// Function to perform bounded BFS from a single source node
vector<int> computeBoundedNodesFromSource(const Graph &G, int source, int radius) {
    vector<int> nodes_within_radius;
    queue<pair<int, int>> q; // pair of (node, distance)
    unordered_set<int> visited;

    q.push(make_pair(source, 0));
    visited.insert(source);
    nodes_within_radius.push_back(source);

    while (!q.empty()) {
        int u = q.front().first;
        int dist = q.front().second;
        q.pop();

        if (dist < radius) {
            for (const auto v : G.adj[u]) {
                if (visited.find(v) == visited.end()) {
                    visited.insert(v);
                    nodes_within_radius.push_back(v);
                    q.push(make_pair(v, dist + 1));
                }
            }
        }
    }

    return nodes_within_radius;
}

// -------------------- Improved Global Filter (GF-≤) implementation --------------------
// The improved global filter checks the sufficient condition in the graph after removing v_rem,
// i.e., in G \ {v_rem}, and allows an equal-length bypass (radius 2h instead of 2h-1).
//
// Implementation notes:
// - We need to test: for all u1, u2 in N_h(v_rem; G),  dist_{G \ {v_rem}}(u1, u2) <= 2h.
// - We verify this by running a radius-bounded BFS from each node in layer h and checking it
//   reaches all nodes in that layer within radius 2h.
// - To avoid heavy per-BFS hash allocations, we reuse a per-thread visited bitmap and a list of
//   touched nodes (so we can reset only what we visited).

struct BoundedBFSWorkspace {
    vector<int> q;
    vector<int> depth;
    vector<int> touched;
    vector<uint8_t> visited; // 0/1 visited bitmap

    BoundedBFSWorkspace() = default;
    explicit BoundedBFSWorkspace(int n) { init(n); }

    void init(int n) {
        visited.assign(n, 0);
        q.clear();
        depth.clear();
        touched.clear();
        // Reserve a modest initial capacity to reduce reallocations; will grow as needed.
        q.reserve(1024);
        depth.reserve(1024);
        touched.reserve(1024);
    }

    inline void clear() {
        for (int v : touched) {
            visited[v] = 0;
        }
        touched.clear();
        q.clear();
        depth.clear();
    }
};

// Mark array for "is in current layer" checks (stamping avoids O(n) clears).
static vector<int> gf_layer_mark;
static int gf_layer_mark_stamp = 1;

// Per-thread workspaces for bounded BFS.
static vector<BoundedBFSWorkspace> gf_workspaces;
static int gf_workspace_n = -1;

inline void ensureGlobalFilterWorkspaces(int n) {
    // Ensure the mark array exists
    if ((int)gf_layer_mark.size() != n) {
        gf_layer_mark.assign(n, 0);
        gf_layer_mark_stamp = 1;
    }

    // Ensure per-thread workspaces exist
    int num_threads = 1;
#if HAVE_OPENMP
    num_threads = omp_get_max_threads();
#endif
    if (gf_workspace_n != n || (int)gf_workspaces.size() != num_threads) {
        gf_workspaces.clear();
        gf_workspaces.reserve(num_threads);
        for (int i = 0; i < num_threads; ++i) {
            gf_workspaces.emplace_back(n);
        }
        gf_workspace_n = n;
    }
}

// Radius-bounded BFS from 'source' within 'radius' hops; counts how many marked targets are reached.
// Targets are nodes v with gf_layer_mark[v] == stamp.
// Early exits once all targets are reached.
inline int boundedBFSCountMarkedTargets(const Graph &graph,
                                       int source,
                                       int radius,
                                       int stamp,
                                       int target_count,
                                       BoundedBFSWorkspace &ws) {
    ws.clear();

    ws.visited[source] = 1;
    ws.touched.push_back(source);
    ws.q.push_back(source);
    ws.depth.push_back(0);

    int reached = (gf_layer_mark[source] == stamp) ? 1 : 0;
    if (reached >= target_count) {
        return reached;
    }

    size_t head = 0;
    while (head < ws.q.size()) {
        int u = ws.q[head];
        int d = ws.depth[head];
        ++head;

        if (d >= radius) {
            continue;
        }

        for (int v : graph.adj[u]) {
            if (!ws.visited[v]) {
                ws.visited[v] = 1;
                ws.touched.push_back(v);
                ws.q.push_back(v);
                ws.depth.push_back(d + 1);

                if (gf_layer_mark[v] == stamp) {
                    ++reached;
                    if (reached >= target_count) {
                        return reached;
                    }
                }
            }
        }
    }
    return reached;
}

// Improved global filter check (GF-≤):
// Returns true iff every pair of nodes in 'layer_nodes' is at distance <= radius in 'graph'.
// Implemented by verifying that from each node, a radius-bounded BFS reaches all nodes in the layer.
inline bool checkLayerAllPairsWithinRadius(const Graph &graph,
                                          const vector<int> &layer_nodes,
                                          int radius,
                                          bool use_parallel) {
    const int target_count = (int)layer_nodes.size();
    if (target_count <= 1) {
        return true;
    }

    ensureGlobalFilterWorkspaces(graph.n);

    // Stamp the targets (avoid overflow by resetting marks if needed)
    if (gf_layer_mark_stamp >= INT_MAX - 2) {
        fill(gf_layer_mark.begin(), gf_layer_mark.end(), 0);
        gf_layer_mark_stamp = 1;
    }
    const int stamp = ++gf_layer_mark_stamp;
    for (int v : layer_nodes) {
        gf_layer_mark[v] = stamp;
    }

    std::atomic<bool> ok(true);

#if HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 1) shared(ok) if (use_parallel)
#endif
    for (int i = 0; i < target_count; ++i) {
        if (!ok.load(std::memory_order_relaxed)) {
            continue;
        }
        const int tid = omp_get_thread_num();
        BoundedBFSWorkspace &ws = gf_workspaces[tid];

        const int u = layer_nodes[i];
        const int reached = boundedBFSCountMarkedTargets(graph, u, radius, stamp, target_count, ws);
        if (reached < target_count) {
            ok.store(false, std::memory_order_relaxed);
        }
    }
    return ok.load(std::memory_order_relaxed);
}
// ------------------ End: Improved Global Filter (GF-≤) implementation ------------------

double computeCentralityFromDistances(const vector<int> &distances) {
    double centrality = 0.0;
    for (int u = 0; u < distances.size(); ++u) {
        if (distances[u] != INF_INT && distances[u] > 0) {
            centrality += get_discount(distances[u]);
        }
    }
    return centrality;
}
// Variant function that returns both distances and nodes at each level using standard BFS
pair<vector<int>, vector<vector<int>>> computeDistancesLevelsFromSource(const Graph &G,
                                                                        int source) {
    int n = G.n;
    vector<int> distances(n, INF_INT);
    vector<vector<int>> levels;
    queue<int> q;

    distances[source] = 0;
    q.push(source);

    // Track the maximum distance encountered to size the levels vector
    int max_distance = 0;

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        int current_distance = distances[u];

        // Ensure levels vector has enough capacity
        if (current_distance >= levels.size()) {
            levels.resize(current_distance + 1);
        }

        // Add current node to its level
        levels[current_distance].push_back(u);
        max_distance = max(max_distance, current_distance);

        for (const auto v : G.adj[u]) {
            if (distances[v] == INF_INT) {
                distances[v] = distances[u] + 1;
                q.push(v);
            }
        }
    }

    return make_pair(distances, levels);
}

// Compute centrality for a single node
double computeSingleCentrality(int v, const Graph &graph = G) {
    double local_centrality = 0.0;

    // Compute distances from v to all other nodes
    vector<int> distances = computeDistancesFromSource(graph, v);

    for (int u = 0; u < graph.n; ++u) {
        if (u == v)
            continue;
        int dist_uv = distances[u];
        if (dist_uv != INF_INT && dist_uv > 0) {
            local_centrality += get_discount(dist_uv);
        }
    }
    return local_centrality;
}

// Compute centrality values based on distance discount - parallelized with reduction
vector<double> computeAllCentrality() {
    int n = G.n;
    vector<double> centrality(n, 0.0);

    // Only use parallelism for larger graphs
    const bool use_parallel = (HAVE_OPENMP && n >= TH_OPENMP_SLOW);

// Parallelize the outer loop for computing centrality with dynamic scheduling
#if HAVE_OPENMP
#pragma omp parallel for schedule(dynamic, 32) shared(G) if (use_parallel)
#endif
    for (int v = 0; v < n; ++v) {
        centrality[v] = computeSingleCentrality(v);
    }
    return centrality;
}

// Update graph metrics after node removal - parallelized updates with size threshold
// v_rem: node to remove
// k_global: hop threshold for global filters
// k_local: hop threshold for local filters
// multiple_nodes_to_remove: whether multiple nodes are being removed in this round
// remaining_after_removal: the remaining nodes after this round
// G_after_removal: the graph after this round

// Hidden inputs from the global variables:
// G: the current graph
// centrality: the centrality values of all nodes
// remaining: the remaining nodes
// updated: the updated nodes

void nodeRemoval(int v_rem,
                 int k_global,
                 int k_local,
                 chrono::high_resolution_clock::time_point node_removal_start =
                     chrono::high_resolution_clock::now()) {
    runtime_stats.node_removal_invocations++;
    const auto source_bfs_start = chrono::high_resolution_clock::now();
    auto [distances, levels] = computeDistancesLevelsFromSource(G, v_rem);
    const auto source_bfs_end = chrono::high_resolution_clock::now();
    runtime_stats.nr_source_bfs_levels_time +=
        chrono::duration_cast<chrono::microseconds>(source_bfs_end - source_bfs_start);
    int ecc = (int)levels.size() - 1; // maximum BFS distance from v_rem within its current connected component
    vector<int> all_remaining_vec(remaining.begin(), remaining.end());
    unordered_set<int> remaining_cur = remaining;

    centrality[v_rem] = 0;
    const auto setup_start = chrono::high_resolution_clock::now();
    int k_max = max(k_global, k_local);
    if (levels.size() < k_max + 1) {
        levels.resize(k_max + 1); // fill with empty vectors
    }
    const auto setup_end = chrono::high_resolution_clock::now();
    runtime_stats.nr_setup_time +=
        chrono::duration_cast<chrono::microseconds>(setup_end - setup_start);

    // Construct the graph G_new after removing v_rem
    const auto graph_clone_start = chrono::high_resolution_clock::now();
    auto G_new = G;
    for (int neighbor : levels[1]) {
        G_new.adj[neighbor].erase(v_rem);
    }
    G_new.adj[v_rem].clear();
    const auto graph_clone_end = chrono::high_resolution_clock::now();
    runtime_stats.nr_graph_clone_remove_time +=
        chrono::duration_cast<chrono::microseconds>(graph_clone_end - graph_clone_start);

    // Global filters (improved GF-≤):
    // Check the sufficient condition in G_new = G \ {v_rem} with radius 2h (allows equal-length bypasses).
    if (enable_global_filters && k_global >= 1) {
        // h = 1 (radius = 2): if hit, distances among all remaining nodes stay unchanged;
        // only remove the contribution of v_rem itself.
        {
            const vector<int> &layer_1_nodes = levels[1];
            const bool use_parallel_gf = (HAVE_OPENMP && layer_1_nodes.size() >= TH_OPENMP_SLOW);
            runtime_stats.gf_layer_nodes_checked[1] += static_cast<long long>(layer_1_nodes.size());
            const auto gf_1hop_check_start = chrono::high_resolution_clock::now();
            const bool gf_1 = checkLayerAllPairsWithinRadius(G_new, layer_1_nodes, 2, use_parallel_gf);
            const auto gf_1hop_check_end = chrono::high_resolution_clock::now();
            runtime_stats.gf_1hop_check_time +=
                chrono::duration_cast<chrono::microseconds>(gf_1hop_check_end - gf_1hop_check_start);

            if (gf_1) {
                const bool use_parallel_upd =
                    (HAVE_OPENMP && all_remaining_vec.size() >= TH_OPENMP_FAST);

                const auto gf_1hop_update_start = chrono::high_resolution_clock::now();
                #if HAVE_OPENMP
                #pragma omp parallel for shared(centrality, distances) if (use_parallel_upd)
                #endif
                for (int u : all_remaining_vec) {
                    if (distances[u] != INF_INT && distances[u] > 0) {
                        centrality[u] -= get_discount(distances[u]);
                    }
                }
                const auto gf_1hop_update_end = chrono::high_resolution_clock::now();
                runtime_stats.gf_1hop_update_time +=
                    chrono::duration_cast<chrono::microseconds>(gf_1hop_update_end - gf_1hop_update_start);

                const auto graph_commit_start = chrono::high_resolution_clock::now();
                G = std::move(G_new);
                const auto graph_commit_end = chrono::high_resolution_clock::now();
                runtime_stats.nr_graph_commit_move_time +=
                    chrono::duration_cast<chrono::microseconds>(graph_commit_end - graph_commit_start);
                cnt_gfs[1]++;
                runtime_stats.gf_affected_nodes[1] += static_cast<long long>(all_remaining_vec.size());
                const auto node_removal_end = chrono::high_resolution_clock::now();
                const auto elapsed = chrono::duration_cast<chrono::microseconds>(node_removal_end - node_removal_start);
                runtime_stats.incremental_node_removal_time += elapsed;
                runtime_stats.gf_total_time += elapsed;
                runtime_stats.gf_round_time[1] += elapsed;
                return;
            }
        }

        // h >= 2: require that all nodes in the h-hop layer (in the original graph) have pairwise
        // distance <= 2h in G_new.
        for (int h = 2; h <= k_global; ++h) {
            // If v_rem's component diameter is smaller than h, higher layers are empty and GF is not useful.
            if (h > ecc) {
                break;
            }
            const vector<int> &layer_h_nodes = levels[h];
            if (layer_h_nodes.empty()) {
                break;
            }

            const bool use_parallel_gf = (HAVE_OPENMP && layer_h_nodes.size() >= TH_OPENMP_SLOW);
            const int radius = 2 * h;
            runtime_stats.gf_layer_nodes_checked[h] += static_cast<long long>(layer_h_nodes.size());
            const auto gf_multihop_check_start = chrono::high_resolution_clock::now();
            const bool gf_h =
                checkLayerAllPairsWithinRadius(G_new, layer_h_nodes, radius, use_parallel_gf);
            const auto gf_multihop_check_end = chrono::high_resolution_clock::now();
            runtime_stats.gf_multihop_check_time +=
                chrono::duration_cast<chrono::microseconds>(gf_multihop_check_end - gf_multihop_check_start);

            if (!gf_h) {
                continue;
            }

            // When global filter is hit for h, we collect the nodes from the first (h - 1) layers
            const auto gf_multihop_local_refresh_start = chrono::high_resolution_clock::now();
            vector<int> local_nodes;
            for (int i = 1; i < h; ++i) {
                local_nodes.insert(local_nodes.end(), levels[i].begin(), levels[i].end());
            }
            vector<vector<int>> nbr_dist_before(local_nodes.size(), vector<int>(G.n, INF_INT));
            vector<vector<int>> nbr_dist_after(local_nodes.size(), vector<int>(G.n, INF_INT));
            bool use_parallel = (HAVE_OPENMP && local_nodes.size() >= TH_OPENMP_SLOW);
            #if HAVE_OPENMP
            #pragma omp parallel for shared(local_nodes) if (use_parallel)
            #endif
            for (int i = 0; i < local_nodes.size(); ++i) {
                int nbr_i = local_nodes[i];
                nbr_dist_before[i] = computeDistancesFromSource(G, nbr_i);
                nbr_dist_after[i] = computeDistancesFromSource(G_new, nbr_i);
                // Update centrality for local node nbr_i
                double centrality_i = 0;
                for (int u : all_remaining_vec) {
                    if (u == nbr_i)
                        continue;
                    if (nbr_dist_after[i][u] != INF_INT && nbr_dist_after[i][u] > 0) {
                        auto new_discount = get_discount(nbr_dist_after[i][u]);
                        centrality_i += new_discount;
                    }
                }
                centrality[nbr_i] = centrality_i;
            }
            const auto gf_multihop_local_refresh_end = chrono::high_resolution_clock::now();
            runtime_stats.gf_multihop_local_refresh_time +=
                chrono::duration_cast<chrono::microseconds>(
                    gf_multihop_local_refresh_end - gf_multihop_local_refresh_start);

            // Remove the local nodes from remaining_cur
            const auto gf_multihop_remaining_update_start = chrono::high_resolution_clock::now();
            for (int u : local_nodes) {
                remaining_cur.erase(u);
            }

            vector<int> remaining_cur_vec(remaining_cur.begin(), remaining_cur.end());
            // Update the centrality for the nodes in remaining_cur
            use_parallel = (HAVE_OPENMP && remaining_cur_vec.size() >= TH_OPENMP_FAST);
            #if HAVE_OPENMP
            #pragma omp parallel for shared(remaining_cur_vec) if (use_parallel)
            #endif
            for (int u : remaining_cur_vec) {
                // Loss from v_rem itself
                if (distances[u] != INF_INT && distances[u] > 0) {
                    double discount = get_discount(distances[u]);
                    centrality[u] -= discount;
                }
                // Loss from the local nodes
                for (int i = 0; i < local_nodes.size(); ++i) {
                    if (nbr_dist_before[i][u] == INF_INT)
                        continue;
                    auto old_discount = get_discount(nbr_dist_before[i][u]);
                    auto new_discount =
                        nbr_dist_after[i][u] == INF_INT ? 0 : get_discount(nbr_dist_after[i][u]);
                    centrality[u] += (new_discount - old_discount);
                }
            }
            const auto gf_multihop_remaining_update_end = chrono::high_resolution_clock::now();
            runtime_stats.gf_multihop_remaining_update_time +=
                chrono::duration_cast<chrono::microseconds>(
                    gf_multihop_remaining_update_end - gf_multihop_remaining_update_start);
            const auto graph_commit_start = chrono::high_resolution_clock::now();
            G = std::move(G_new);
            const auto graph_commit_end = chrono::high_resolution_clock::now();
            runtime_stats.nr_graph_commit_move_time +=
                chrono::duration_cast<chrono::microseconds>(graph_commit_end - graph_commit_start);
            cnt_gfs[h]++;
            runtime_stats.gf_affected_nodes[h] += static_cast<long long>(all_remaining_vec.size());
            runtime_stats.gf_local_nodes[h] += static_cast<long long>(local_nodes.size());
            runtime_stats.gf_remaining_nodes[h] += static_cast<long long>(remaining_cur_vec.size());
            const auto node_removal_end = chrono::high_resolution_clock::now();
            const auto elapsed = chrono::duration_cast<chrono::microseconds>(node_removal_end - node_removal_start);
            runtime_stats.incremental_node_removal_time += elapsed;
            runtime_stats.gf_total_time += elapsed;
            runtime_stats.gf_round_time[h] += elapsed;
            return;
        }
    }

    // When it reaches here, the global filter is not hit for any considered h.
    // If local filters are disabled, recompute every remaining node from scratch.
    if (!enable_local_filters) {
        runtime_stats.lf_path_invocations++;
        auto fallback_nodes = all_remaining_vec;
        runtime_stats.lf_classified_nodes += static_cast<long long>(fallback_nodes.size());
        runtime_stats.lf_slow_nodes += static_cast<long long>(fallback_nodes.size());
        bool use_parallel = (HAVE_OPENMP && fallback_nodes.size() >= TH_OPENMP_SLOW);
        const auto lf_slow_recompute_start = chrono::high_resolution_clock::now();
#if HAVE_OPENMP
#pragma omp parallel for shared(fallback_nodes) if (use_parallel)
#endif
        for (int u : fallback_nodes) {
            centrality[u] = computeSingleCentrality(u, G_new);
        }
        const auto lf_slow_recompute_end = chrono::high_resolution_clock::now();
        runtime_stats.lf_slow_recompute_time +=
            chrono::duration_cast<chrono::microseconds>(lf_slow_recompute_end - lf_slow_recompute_start);

        const auto graph_commit_start = chrono::high_resolution_clock::now();
        G = std::move(G_new);
        const auto graph_commit_end = chrono::high_resolution_clock::now();
        runtime_stats.nr_graph_commit_move_time +=
            chrono::duration_cast<chrono::microseconds>(graph_commit_end - graph_commit_start);
        const auto node_removal_end = chrono::high_resolution_clock::now();
        const auto elapsed = chrono::duration_cast<chrono::microseconds>(node_removal_end - node_removal_start);
        runtime_stats.incremental_node_removal_time += elapsed;
        runtime_stats.lf_total_time += elapsed;
        runtime_stats.lf_round_time += elapsed;
        return;
    }

    // When it reaches here, the global filter is not hit for any considered h.
    // So we now consider local filters.

    // First collect local nodes up to k_local hops
    runtime_stats.lf_path_invocations++;
    const auto lf_setup_start = chrono::high_resolution_clock::now();
    vector<int> local_nodes;
    vector<pair<int, int>> hop_ranges(k_local + 1, {-1, -1}); // (start_idx, end_idx) for each hop
    for (int i = 1; i <= k_local; ++i) {
        int start_idx = local_nodes.size();
        local_nodes.insert(local_nodes.end(), levels[i].begin(), levels[i].end());
        int end_idx = local_nodes.size() - 1;
        hop_ranges[i] = {start_idx, end_idx};
    }
    vector<vector<int>> nbr_dist_before(local_nodes.size(), vector<int>(G.n, INF_INT));
    vector<vector<int>> nbr_dist_after(local_nodes.size(), vector<int>(G.n, INF_INT));
    const auto lf_setup_end = chrono::high_resolution_clock::now();
    runtime_stats.lf_setup_time +=
        chrono::duration_cast<chrono::microseconds>(lf_setup_end - lf_setup_start);
    runtime_stats.lf_local_nodes += static_cast<long long>(local_nodes.size());
    const auto lf_refresh_start = chrono::high_resolution_clock::now();
    bool use_parallel = (HAVE_OPENMP && local_nodes.size() >= TH_OPENMP_SLOW);
    #if HAVE_OPENMP
    #pragma omp parallel for shared(local_nodes) if (use_parallel)
    #endif
    for (int i = 0; i < local_nodes.size(); ++i) {
        int nbr_i = local_nodes[i];
        nbr_dist_before[i] = computeDistancesFromSource(G, nbr_i);
        nbr_dist_after[i] = computeDistancesFromSource(G_new, nbr_i);
        // Update centrality for local node nbr_i
        double centrality_i = 0;
        for (int u : all_remaining_vec) {
            if (u == nbr_i)
                continue;
            if (nbr_dist_after[i][u] != INF_INT && nbr_dist_after[i][u] > 0) {
                auto new_discount = get_discount(nbr_dist_after[i][u]);
                centrality_i += new_discount;
            }
        }
        centrality[nbr_i] = centrality_i;
    }
    const auto lf_refresh_end = chrono::high_resolution_clock::now();
    runtime_stats.lf_local_node_refresh_time +=
        chrono::duration_cast<chrono::microseconds>(lf_refresh_end - lf_refresh_start);

    // Remove the local nodes from remaining_cur
    const auto lf_remaining_prepare_start = chrono::high_resolution_clock::now();
    for (int u : local_nodes) {
        remaining_cur.erase(u);
    }
    vector<int> remaining_cur_vec(remaining_cur.begin(), remaining_cur.end());
    const auto lf_remaining_prepare_end = chrono::high_resolution_clock::now();
    runtime_stats.lf_remaining_prepare_time +=
        chrono::duration_cast<chrono::microseconds>(lf_remaining_prepare_end - lf_remaining_prepare_start);

    // For each node in remaining_cur_vec, first check whether it is
    // (1) fast node, i.e., only local update is required; we also record the number of hops we need
    // to consider for it (2) slow node, i.e., we need to do full BFS for it
    vector<vector<int>> fast_nodes(
        k_local); // e.g., fast_nodes[0] contains nodes that only lose centrality from v_rem itself
    vector<int> slow_nodes;
    slow_nodes.reserve(remaining_cur_vec.size());
    runtime_stats.lf_classified_nodes += static_cast<long long>(remaining_cur_vec.size());

    const auto lf_classification_start = chrono::high_resolution_clock::now();
    for (int u : remaining_cur_vec) {
        if (distances[u] == INF_INT)
            continue; // u and v_rem are not connected

        bool lf_any = false;
        // Check the local filters for each hop
        for (int h = 1; h <= k_local; ++h) {
            bool lf_h = true;
            // If all h-hop neighbors do not change distance, then u is a fast node w.r.t. h - 1
            auto [start_idx, end_idx] = hop_ranges[h];
            for (int i = start_idx; i <= end_idx; ++i) {
                int nbr_i = local_nodes[i];
                int dist_before_i = nbr_dist_before[i][u];
                int dist_after_i = nbr_dist_after[i][u];
                if (dist_before_i != dist_after_i) {
                    lf_h = false;
                    break;
                }
            }

            if (lf_h) {
                fast_nodes[h - 1].push_back(u);
                lf_any = true;
                break;
            }
        }
        if (!lf_any) {
            slow_nodes.push_back(u);
        }
    }
    const auto lf_classification_end = chrono::high_resolution_clock::now();
    runtime_stats.lf_classification_time +=
        chrono::duration_cast<chrono::microseconds>(lf_classification_end - lf_classification_start);

    // Deal with fast nodes
    const auto lf_fast_update_start = chrono::high_resolution_clock::now();
    for (int h = 0; h < k_local; ++h) {
        auto &fast_nodes_h = fast_nodes[h];
        // Skip if fast_nodes_h is empty
        if (fast_nodes_h.empty())
            continue;
        runtime_stats.lf_fast_nodes[h + 1] += static_cast<long long>(fast_nodes_h.size());

        bool use_parallel = (HAVE_OPENMP && fast_nodes_h.size() >= TH_OPENMP_FAST);
        #if HAVE_OPENMP
        #pragma omp parallel for shared(fast_nodes_h) if (use_parallel)
        #endif
        for (int u : fast_nodes_h) {
            // Loss from v_rem itself
            if (distances[u] != INF_INT && distances[u] > 0) {
                double discount = get_discount(distances[u]);
                centrality[u] -= discount;
            }
            // Loss from the local nodes up to h hops
            if (h > 0) {
                auto end_idx = hop_ranges[h].second;
                for (int i = 0; i <= end_idx; ++i) {
                    if (nbr_dist_before[i][u] == INF_INT)
                        continue;
                    auto old_discount = get_discount(nbr_dist_before[i][u]);
                    auto new_discount = get_discount(nbr_dist_after[i][u]);
                    centrality[u] += (new_discount - old_discount);
                }
            }
        }
    }
    const auto lf_fast_update_end = chrono::high_resolution_clock::now();
    runtime_stats.lf_fast_update_time +=
        chrono::duration_cast<chrono::microseconds>(lf_fast_update_end - lf_fast_update_start);

    // Deal with slow nodes
    runtime_stats.lf_slow_nodes += static_cast<long long>(slow_nodes.size());
    const auto lf_slow_recompute_start = chrono::high_resolution_clock::now();
    use_parallel = (HAVE_OPENMP && slow_nodes.size() >= TH_OPENMP_SLOW);
    #if HAVE_OPENMP
    #pragma omp parallel for shared(slow_nodes) if (use_parallel)
    #endif
    for (int u : slow_nodes) {
        centrality[u] = computeSingleCentrality(u, G_new);
    }
    const auto lf_slow_recompute_end = chrono::high_resolution_clock::now();
    runtime_stats.lf_slow_recompute_time +=
        chrono::duration_cast<chrono::microseconds>(lf_slow_recompute_end - lf_slow_recompute_start);

    const auto graph_commit_start = chrono::high_resolution_clock::now();
    G = std::move(G_new);
    const auto graph_commit_end = chrono::high_resolution_clock::now();
    runtime_stats.nr_graph_commit_move_time +=
        chrono::duration_cast<chrono::microseconds>(graph_commit_end - graph_commit_start);
    const auto node_removal_end = chrono::high_resolution_clock::now();
    const auto elapsed = chrono::duration_cast<chrono::microseconds>(node_removal_end - node_removal_start);
    runtime_stats.incremental_node_removal_time += elapsed;
    runtime_stats.lf_total_time += elapsed;
    runtime_stats.lf_round_time += elapsed;
}

// Optimized batch node removal function
void batchRemoveNodes(const vector<int>& nodes_to_remove, Graph& target_graph) {
    // Pre-compute all affected neighbors to minimize hash table operations
    unordered_set<int> nodes_to_remove_set(nodes_to_remove.begin(), nodes_to_remove.end());
    unordered_map<int, vector<int>> neighbors_to_update;

    // Collect all neighbors that need updates
    for (int node : nodes_to_remove) {
        for (int neighbor : target_graph.adj[node]) {
            if (nodes_to_remove_set.find(neighbor) == nodes_to_remove_set.end()) {
                neighbors_to_update[neighbor].push_back(node);
            }
        }
    }

    // Batch remove nodes from their neighbors' adjacency lists
    const bool use_parallel = (HAVE_OPENMP && neighbors_to_update.size() >= TH_OPENMP_FAST);
    vector<pair<int, vector<int>>> neighbors_vec(neighbors_to_update.begin(), neighbors_to_update.end());

    #if HAVE_OPENMP
    #pragma omp parallel for shared(neighbors_vec, target_graph) if (use_parallel)
    #endif
    for (auto& [neighbor, nodes_to_erase] : neighbors_vec) {
        for (int node : nodes_to_erase) {
            target_graph.adj[neighbor].erase(node);
        }
    }

    // Clear adjacency lists for removed nodes
    #if HAVE_OPENMP
    #pragma omp parallel for shared(nodes_to_remove, target_graph) if (use_parallel)
    #endif
    for (int node : nodes_to_remove) {
        target_graph.adj[node].clear();
    }
}

// Memory-optimized batch node removal with capacity pre-allocation
void batchRemoveNodesOptimized(const vector<int>& nodes_to_remove, Graph& target_graph) {
    if (nodes_to_remove.empty()) return;

    // Pre-compute all affected neighbors to minimize hash table operations
    unordered_set<int> nodes_to_remove_set;
    nodes_to_remove_set.reserve(nodes_to_remove.size());
    nodes_to_remove_set.insert(nodes_to_remove.begin(), nodes_to_remove.end());

    unordered_map<int, vector<int>> neighbors_to_update;
    neighbors_to_update.reserve(nodes_to_remove.size() * 10); // Rough estimate

    // Collect all neighbors that need updates
    for (int node : nodes_to_remove) {
        const auto& adj_list = target_graph.adj[node];
        for (int neighbor : adj_list) {
            if (nodes_to_remove_set.find(neighbor) == nodes_to_remove_set.end()) {
                neighbors_to_update[neighbor].push_back(node);
            }
        }
    }

    // Batch remove nodes from their neighbors' adjacency lists
    const bool use_parallel = (HAVE_OPENMP && neighbors_to_update.size() >= TH_OPENMP_FAST);

    if (use_parallel) {
        vector<pair<int, vector<int>>> neighbors_vec;
        neighbors_vec.reserve(neighbors_to_update.size());
        neighbors_vec.assign(neighbors_to_update.begin(), neighbors_to_update.end());

        #if HAVE_OPENMP
        #pragma omp parallel for shared(neighbors_vec, target_graph)
        #endif
        for (size_t i = 0; i < neighbors_vec.size(); ++i) {
            auto& [neighbor, nodes_to_erase] = neighbors_vec[i];
            for (int node : nodes_to_erase) {
                target_graph.adj[neighbor].erase(node);
            }
        }
    } else {
        for (auto& [neighbor, nodes_to_erase] : neighbors_to_update) {
            for (int node : nodes_to_erase) {
                target_graph.adj[neighbor].erase(node);
            }
        }
    }

    // Clear adjacency lists for removed nodes in parallel
    const bool use_parallel_clear = (HAVE_OPENMP && nodes_to_remove.size() >= TH_OPENMP_FAST);
    #if HAVE_OPENMP
    #pragma omp parallel for shared(nodes_to_remove, target_graph) if (use_parallel_clear)
    #endif
    for (size_t i = 0; i < nodes_to_remove.size(); ++i) {
        target_graph.adj[nodes_to_remove[i]].clear();
    }
}

// Optimized graph creation after node removal without full copy
Graph createGraphAfterRemoval(const vector<int>& nodes_to_remove) {
    Graph G_after_removal = G;  // Still need a copy, but we'll optimize the removal
    batchRemoveNodesOptimized(nodes_to_remove, G_after_removal);
    return G_after_removal;
}

int main(int argc, char *argv[]) {
    // Default values
    string file_path = "";
    string output_path = "";
    bool verbose = false;
    discount_type = "poly";
    discount_param = 1.0;
    dist_max = INF_INT; // Always set to infinity
    int k_global = 2;
    int k_local = 2;
    double from_scratch_threshold = 0.01;
    enable_global_filters = true;
    enable_local_filters = true;
    enable_fallback_batch = true;
    runtime_breakdown_enabled = false;

    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        string arg = argv[i];

        if (arg == "-v" || arg == "--verbose") {
            verbose = true;
        }
        else if (arg == "--no-gf") {
            enable_global_filters = false;
        }
        else if (arg == "--no-lf") {
            enable_local_filters = false;
        }
        else if (arg == "--no-fb") {
            enable_fallback_batch = false;
        }
        else if (arg == "--runtime-breakdown") {
            runtime_breakdown_enabled = true;
        }
        else if (arg == "-i" || arg == "--input") {
            if (i + 1 < argc) {
                file_path = argv[++i];
            } else {
                cerr << "Error: " << arg << " requires a value" << endl;
                return 1;
            }
        }
        else if (arg == "-o" || arg == "--output") {
            if (i + 1 < argc) {
                output_path = argv[++i];
            } else {
                cerr << "Error: " << arg << " requires a value" << endl;
                return 1;
            }
        }
        else if (arg == "-d" || arg == "--discount-type") {
            if (i + 1 < argc) {
                discount_type = argv[++i];
            } else {
                cerr << "Error: " << arg << " requires a value" << endl;
                return 1;
            }
        }
        else if (arg == "-p" || arg == "--discount-param") {
            if (i + 1 < argc) {
                discount_param = stod(argv[++i]);
            } else {
                cerr << "Error: " << arg << " requires a value" << endl;
                return 1;
            }
        }
        else if (arg == "-kg" || arg == "--k-global") {
            if (i + 1 < argc) {
                k_global = stoi(argv[++i]);
            } else {
                cerr << "Error: " << arg << " requires a value" << endl;
                return 1;
            }
        }
        else if (arg == "-kl" || arg == "--k-local") {
            if (i + 1 < argc) {
                k_local = stoi(argv[++i]);
            } else {
                cerr << "Error: " << arg << " requires a value" << endl;
                return 1;
            }
        }
        else if (arg == "-t" || arg == "--threshold") {
            if (i + 1 < argc) {
                from_scratch_threshold = stod(argv[++i]);
            } else {
                cerr << "Error: " << arg << " requires a value" << endl;
                return 1;
            }
        }
        else if (arg == "-h" || arg == "--help") {
            cout << "Usage: " << argv[0] << " -i <graph_file> -o <output_file> [options]" << endl;
            cout << endl;
            cout << "Required arguments:" << endl;
            cout << "  -i, --input <file>           Input graph file path" << endl;
            cout << "  -o, --output <file>          Output file path" << endl;
            cout << endl;
            cout << "Optional arguments:" << endl;
            cout << "  -d, --discount-type <type>   Discount function: 'poly' or 'exp' (default: poly)" << endl;
            cout << "  -p, --discount-param <val>   Discount parameter value (default: 1.0)" << endl;
            cout << "  -kg, --k-global <val>        Global filter hop threshold, positive integer (default: 2)" << endl;
            cout << "  -kl, --k-local <val>         Local filter hop threshold, positive integer (default: 2)" << endl;
            cout << "  -t, --threshold <val>        From-scratch computation threshold ratio (default: 0.01)" << endl;
            cout << "      --no-gf                  Disable global filters" << endl;
            cout << "      --no-lf                  Disable local filters" << endl;
            cout << "      --no-fb                  Disable fallback from-scratch updates" << endl;
            cout << "      --runtime-breakdown      Print detailed runtime breakdown and analysis" << endl;
            cout << "  -v, --verbose                Print verbose output" << endl;
            cout << "  -h, --help                   Show this help message" << endl;
            cout << endl;
            cout << "Examples:" << endl;
            cout << "  " << argv[0] << " -i graph.txt -o output.txt -v" << endl;
            cout << "  " << argv[0] << " -i graph.txt -o output.txt -d exp -p 2.0 -kg 3 -kl 2" << endl;
            cout << "  " << argv[0] << " -i graph.txt -o output.txt --no-gf" << endl;
            cout << "  " << argv[0] << " -i graph.txt -o output.txt --runtime-breakdown" << endl;
            return 0;
        }
        else if (file_path.empty()) {
            // First positional argument (for backward compatibility)
            file_path = arg;
        }
        else if (output_path.empty()) {
            // Second positional argument (for backward compatibility)
            output_path = arg;
        }
        else {
            cerr << "Error: Unknown argument '" << arg << "'" << endl;
            cerr << "Use -h or --help for usage information" << endl;
            return 1;
        }
    }

    // Check required arguments
    if (file_path.empty() || output_path.empty()) {
        cerr << "Error: Both input and output file paths are required" << endl;
        cerr << "Usage: " << argv[0] << " -i <graph_file> -o <output_file> [options]" << endl;
        cerr << "Use -h or --help for detailed usage information" << endl;
        return 1;
    }

    if (discount_type != "poly" && discount_type != "exp") {
        cerr << "Error: discount_type must be 'poly' or 'exp'" << endl;
        return 1;
    }

    if (discount_param <= 0 || k_global <= 0 || k_local <= 0 || from_scratch_threshold <= 0 || from_scratch_threshold > 1) {
        cerr << "Error: discount_param must be positive, k_global and k_local must be positive integers, "
             << "from_scratch_threshold must be between 0 and 1" << endl;
        return 1;
    }

    cout << "discount_type: " << discount_type << ", discount_param: " << discount_param
         << ", k_global: " << k_global << ", k_local: " << k_local
         << ", from_scratch_threshold: " << from_scratch_threshold
         << ", global_filters: " << (enable_global_filters ? "on" : "off")
         << ", local_filters: " << (enable_local_filters ? "on" : "off")
         << ", fallback_batch: " << (enable_fallback_batch ? "on" : "off")
         << ", runtime_breakdown: " << (runtime_breakdown_enabled ? "on" : "off") << endl;

    // Initialize cache
    init_cache();
    cnt_gfs.resize(k_global + 1, 0);
    resetRuntimeStats(k_global, k_local);

    // Read graph
    ifstream file(file_path);
    if (!file.is_open()) {
        cerr << "Error: Could not open file " << file_path << endl;
        return 1;
    }

    set<int> unique_vertices;
    vector<pair<int, int>> edges;
    string line;

    while (getline(file, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        istringstream iss(line);
        int u, v;
        if (!(iss >> u >> v))
            continue;
        unique_vertices.insert(u);
        unique_vertices.insert(v);
        edges.push_back({u, v});
    }

    // Create vertex mapping and graph
    unordered_map<int, int> vertex_map;
    vector<int> reverse_map;
    int new_id = 0;
    for (int v : unique_vertices) {
        vertex_map[v] = new_id++;
        reverse_map.push_back(v);
    }

    int n = unique_vertices.size();
    G = Graph(n);

    cout << "Number of nodes: " << n << ", number of edges: " << edges.size() << endl;

    for (const auto &[u, v] : edges) {
        int mapped_u = vertex_map[u];
        int mapped_v = vertex_map[v];
        G.addEdge(mapped_u, mapped_v);
    }

    for (int i = 0; i < n; ++i)
        remaining.insert(i);

    // Start timing
    auto start_time = chrono::high_resolution_clock::now();

    // Compute initial centrality values for all nodes
    centrality = computeAllCentrality();

    // Print the time used for initial centrality computation
    auto initial_centrality_time = chrono::high_resolution_clock::now();
    auto initial_centrality_duration = chrono::duration_cast<chrono::microseconds>(initial_centrality_time - start_time);
    cout << "Time used for initial centrality computation: " << fixed << setprecision(3) << initial_centrality_duration.count() / 1000.0 << " milliseconds" << endl;

    cout << "Initial centrality computed" << endl;

    vector<double> coreness(n, 0.0);

    double cur_coreness = 0.0;
    int total_nodes = n;
    bool early_stopping = false;

    // Find the minimum centrality value
    int min_node = *remaining.begin();
    double min_centrality = centrality[min_node];
    for (int node : remaining) {
        if (centrality[node] < min_centrality) {
            min_centrality = centrality[node];
        }
    }
    cur_coreness = min_centrality;

    while (!remaining.empty()) {
        // Collect nodes to remove
        vector<int> nodes_to_remove;
        for (int node : remaining) {
            if (centrality[node] <= cur_coreness) {
                nodes_to_remove.push_back(node);
            }
        }
        while (!nodes_to_remove.empty()) {
            // Asign coreness to nodes to remove
            for (int node : nodes_to_remove) {
                coreness[node] = cur_coreness;
            }
            // If all the nodes are going to be removed, we do early stopping
            if (nodes_to_remove.size() == remaining.size()) {
                auto early_stop_round_start = chrono::high_resolution_clock::now();
                early_stopping = true;
                runtime_stats.early_stop_count++;
                runtime_stats.early_stopping_skipped_nodes = remaining.size();
                auto early_stop_round_end = chrono::high_resolution_clock::now();
                runtime_stats.early_stop_round_time +=
                    chrono::duration_cast<chrono::microseconds>(
                        early_stop_round_end - early_stop_round_start);
                break;
            }
            // When the number of nodes_to_remove >= from_scratch_threshold * n, we do from scratch
            if (enable_fallback_batch &&
                nodes_to_remove.size() >= from_scratch_threshold * remaining.size()) {
                auto fallback_round_start = chrono::high_resolution_clock::now();
                runtime_stats.fallback_count++;
                runtime_stats.fallback_removed_nodes += static_cast<long long>(nodes_to_remove.size());
                // Remove nodes from remaining set first
                for (int node : nodes_to_remove) {
                    remaining.erase(node);
                }
                // Use optimized batch removal
                auto fallback_batch_remove_start = chrono::high_resolution_clock::now();
                batchRemoveNodesOptimized(nodes_to_remove, G);
                auto fallback_batch_remove_end = chrono::high_resolution_clock::now();
                runtime_stats.fallback_batch_remove_time +=
                    chrono::duration_cast<chrono::microseconds>(fallback_batch_remove_end - fallback_batch_remove_start);
                // Recompute centrality for the remaining nodes
                vector<int> remaining_vec(remaining.begin(), remaining.end());
                runtime_stats.fallback_recomputed_nodes += static_cast<long long>(remaining_vec.size());
                const bool use_parallel = (HAVE_OPENMP && remaining_vec.size() >= TH_OPENMP_SLOW);
                auto fallback_recompute_start = chrono::high_resolution_clock::now();
                #if HAVE_OPENMP
                #pragma omp parallel for shared(centrality) if (use_parallel)
                #endif
                for (int node : remaining_vec) {
                    centrality[node] = computeSingleCentrality(node, G);
                }
                auto fallback_recompute_end = chrono::high_resolution_clock::now();
                runtime_stats.fallback_recompute_time +=
                    chrono::duration_cast<chrono::microseconds>(fallback_recompute_end - fallback_recompute_start);
                auto fallback_round_end = chrono::high_resolution_clock::now();
                runtime_stats.fallback_round_time +=
                    chrono::duration_cast<chrono::microseconds>(
                        fallback_round_end - fallback_round_start);
            } else {
                // For each node to remove, we do nodeRemoval
                for (int node : nodes_to_remove) {
                    auto node_round_start = chrono::high_resolution_clock::now();
                    remaining.erase(node);
                    nodeRemoval(node, k_global, k_local, node_round_start);
                }
            }

            if (verbose) {
                // Print the current progress
                auto current_time = chrono::high_resolution_clock::now();
                auto elapsed = chrono::duration_cast<chrono::microseconds>(current_time - start_time);
                cout << "Processing coreness: " << cur_coreness << ", remaining nodes: " << remaining.size()
                    << " (" << fixed << setprecision(1) << (100.0 * remaining.size() / n) << "%)"
                    << ", elapsed time: " << fixed << setprecision(3) << elapsed.count() / 1000.0
                    << " milliseconds" << endl;
            }

            // Re-collect nodes to remove
            nodes_to_remove.clear();
            for (int node : remaining) {
                if (centrality[node] <= cur_coreness) {
                    nodes_to_remove.push_back(node);
                }
            }
        }

        if (verbose) {
            // Calculate and display elapsed time at the beginning of each iteration
            auto current_time = chrono::high_resolution_clock::now();
            auto elapsed = chrono::duration_cast<chrono::microseconds>(current_time - start_time);

            // Print the current coreness, remaining nodes, and elapsed time
            cout << "Finishing coreness: " << cur_coreness << ", remaining nodes: " << remaining.size()
                << " (" << fixed << setprecision(1) << (100.0 * remaining.size() / n) << "%)"
                << ", elapsed time: " << fixed << setprecision(3) << elapsed.count() / 1000.0
                << " milliseconds" << endl;
        }

        if (early_stopping) {
            break;
        }
        // Find the next coreness level
        min_node = *remaining.begin();
        min_centrality = centrality[min_node];
        for (int node : remaining) {
            if (centrality[node] < min_centrality) {
                min_centrality = centrality[node];
            }
        }
        cur_coreness = min_centrality;
    }

    // End timing
    auto end_time = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::microseconds>(end_time - start_time);

    printMemoryUsage("After all iterations");
    cout << "Running time: " << fixed << setprecision(3) << duration.count() / 1000.0 << " milliseconds"
         << endl;
    if (runtime_breakdown_enabled) {
        printRuntimeBreakdownSummary(duration, initial_centrality_duration, k_global, k_local);
    }

    // Output results
    ofstream output_file(output_path);
    if (!output_file.is_open()) {
        cerr << "Error: Could not open output file " << output_path << endl;
        return 1;
    }
    output_file << fixed << setprecision(12);

    for (int i = 0; i < n; ++i) {
        output_file << reverse_map[i] << " " << coreness[i] << endl;
    }

    cout << "Input graph: " << n << " nodes, " << edges.size() << " edges" << endl;

    // Print the times of global filter hit
    for (int i = 1; i <= k_global; ++i) {
        cout << "Global filter hit at " << i << "-hop: " << cnt_gfs[i] << endl;
    }

    return 0;
}
