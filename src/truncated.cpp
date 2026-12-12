// Exact current-induced-graph f_H peeling. H=0 means full distance.
#include <bits/stdc++.h>
#include <omp.h>
#include <sched.h>
#include <sys/resource.h>
using namespace std;
using Clock=chrono::steady_clock;
struct Scratch {
    vector<uint32_t> seen; vector<int> q; uint32_t epoch=0;
    unsigned long long calls=0,visits=0,edge_scans=0;
    explicit Scratch(int n):seen(n,0){}
    void begin(){if(++epoch==0){fill(seen.begin(),seen.end(),0);epoch=1;}q.clear();++calls;}
};
struct Heap {
    vector<int> heap,pos; vector<long double>&score;
    explicit Heap(vector<long double>&s):pos(s.size(),-1),score(s){}
    bool less(int a,int b){return score[a]!=score[b]?score[a]<score[b]:a<b;}
    void swap_at(int a,int b){swap(heap[a],heap[b]);pos[heap[a]]=a;pos[heap[b]]=b;}
    void up(int p){while(p && less(heap[p],heap[(p-1)/2])){int parent=(p-1)/2;swap_at(p,parent);p=parent;}}
    void add(int u){pos[u]=heap.size();heap.push_back(u);up(pos[u]);}
    void changed(int u){int p=pos[u];up(p);p=pos[u];for(;;){int c=2*p+1;if(c>=(int)heap.size())break;if(c+1<(int)heap.size()&&less(heap[c+1],heap[c]))++c;if(!less(heap[c],heap[p]))break;swap_at(c,p);p=c;}}
    int pop(){int u=heap[0];swap_at(0,heap.size()-1);heap.pop_back();pos[u]=-1;if(!heap.empty())changed(heap[0]);return u;}
};
int main(int argc,char**argv){try{
    if(argc!=6)throw runtime_error("usage: truncated graph output poly|exp parameter H(0=full)");
    string family=argv[3];double rate=stod(argv[4]);int H=stoi(argv[5]);
    if(H<0||!isfinite(rate)||rate<=0||(family!="poly"&&family!="exp")||(family=="exp"&&rate<=1))throw runtime_error("Invalid DDF/H");
    ifstream in(argv[1]);if(!in)throw runtime_error("Cannot read graph");
    set<long long> nodes;vector<pair<long long,long long>> edges;string line;
    while(getline(in,line)){if(line.empty()||line[0]=='#')continue;istringstream s(line);long long a,b;if(!(s>>a>>b))continue;nodes.insert(a);nodes.insert(b);if(a!=b)edges.push_back(minmax(a,b));}
    if(nodes.empty())throw runtime_error("Empty graph unsupported");
    vector<long long> ids(nodes.begin(),nodes.end());int n=ids.size();if(!H||H>n)H=n;
    unordered_map<long long,int> index;for(int i=0;i<n;++i)index[ids[i]]=i;
    sort(edges.begin(),edges.end());edges.erase(unique(edges.begin(),edges.end()),edges.end());
    vector<vector<int>> adj(n);for(auto [a,b]:edges){adj[index[a]].push_back(index[b]);adj[index[b]].push_back(index[a]);}
    vector<unsigned char> active(n,1);
    // Same scope as supplied full BiFiPeel: graph ingestion/construction excluded,
    // solver initialization and peeling included, score serialization excluded.
    auto start=Clock::now();
    vector<long double> weight(H+1);for(int d=1;d<=H;++d)weight[d]=family=="poly"?powl((long double)d,-rate):powl((long double)rate,1-d);
    vector<long double> score(n),core(n);Heap heap(score);
    int workers=omp_get_max_threads();vector<Scratch> scratch;for(int i=0;i<workers;++i)scratch.emplace_back(n);
    vector<int> observed_team(workers),observed_cpu(workers,-1);vector<string> observed_affinity(workers);
    auto observe=[&](){int t=omp_get_thread_num();observed_team[t]=omp_get_num_threads();observed_cpu[t]=sched_getcpu();cpu_set_t mask;CPU_ZERO(&mask);if(sched_getaffinity(0,sizeof(mask),&mask))throw runtime_error("affinity failed");for(int c=0;c<CPU_SETSIZE;++c)if(CPU_ISSET(c,&mask))observed_affinity[t]+=(observed_affinity[t].empty()?"":",")+to_string(c);};
    auto bfs=[&](int source,Scratch&s){
        s.begin();s.q.push_back(source);s.seen[source]=s.epoch;size_t head=0,end=1;long double result=0;
        for(int depth=0;depth<H&&head<end;++depth){size_t before=s.q.size();
            for(;head<end;++head){int u=s.q[head];s.edge_scans+=adj[u].size();for(int v:adj[u])if(active[v]&&s.seen[v]!=s.epoch){s.seen[v]=s.epoch;s.q.push_back(v);}}
            end=s.q.size();result+=(end-before)*weight[depth+1];
        }
        s.visits+=s.q.size();return result;
    };
    #pragma omp parallel
    {
        observe();
        #pragma omp for schedule(dynamic,8)
        for(int u=0;u<n;++u)score[u]=bfs(u,scratch[omp_get_thread_num()]);
    }
    for(int u=0;u<n;++u)heap.add(u);
    auto initialized=Clock::now();
    long double threshold=0;unsigned long long affected_total=0,survivor_total=0,batches=0,removed_count=0;
    Scratch ball(n);vector<int> batch,affected;vector<long double> pending;batch.reserve(n);affected.reserve(n);
    while(!heap.heap.empty()){
        threshold=max(threshold,score[heap.heap[0]]);batch.clear();
        while(!heap.heap.empty()&&score[heap.heap[0]]<=threshold){int u=heap.pop();batch.push_back(u);core[u]=threshold;}
        ++batches;removed_count+=batch.size();
        if(heap.heap.empty())break;
        // Multi-source PRE-deletion search is exactly the union of old H-balls.
        // Every source whose counted <=H path can change is inside this union.
        ball.begin();for(int u:batch){ball.seen[u]=ball.epoch;ball.q.push_back(u);}
        size_t head=0,end=ball.q.size();
        for(int depth=0;depth<H&&head<end;++depth){for(;head<end;++head){int u=ball.q[head];ball.edge_scans+=adj[u].size();for(int v:adj[u])if(active[v]&&ball.seen[v]!=ball.epoch){ball.seen[v]=ball.epoch;ball.q.push_back(v);}}end=ball.q.size();}
        ball.visits+=ball.q.size();
        for(int u:batch)active[u]=0;
        affected.clear();for(int u:ball.q)if(active[u])affected.push_back(u);
        affected_total+=affected.size();survivor_total+=heap.heap.size();
        pending.resize(affected.size());
        #pragma omp parallel for schedule(dynamic,8) if(affected.size()>=20)
        for(size_t i=0;i<affected.size();++i)pending[i]=bfs(affected[i],scratch[omp_get_thread_num()]);
        // Commit one key at a time, retaining the heap invariant throughout.
        for(size_t i=0;i<affected.size();++i){int u=affected[i];score[u]=pending[i];heap.changed(u);}
    }
    auto end=Clock::now();
    unsigned long long calls=0,visits=0,scans=0;for(auto&s:scratch){calls+=s.calls;visits+=s.visits;scans+=s.edge_scans;}
    ofstream out(argv[2]);if(!out)throw runtime_error("Cannot write scores");out<<setprecision(18);for(int u=0;u<n;++u)out<<ids[u]<<' '<<core[u]<<'\n';out.close();if(!out)throw runtime_error("Score write failed");
    cout<<setprecision(17)<<"TRUNCATION_STATS {\"n\":"<<n<<",\"m\":"<<edges.size()<<",\"algorithm_seconds\":"<<chrono::duration<double>(end-start).count()<<",\"initialization_seconds\":"<<chrono::duration<double>(initialized-start).count()<<",\"update_seconds\":"<<chrono::duration<double>(end-initialized).count()<<",\"batches\":"<<batches<<",\"assigned_nodes\":"<<removed_count<<",\"bfs_calls\":"<<calls<<",\"bfs_visited_nodes\":"<<visits<<",\"bfs_scanned_edges\":"<<scans<<",\"ball_visited_nodes\":"<<ball.visits<<",\"affected_sources\":"<<affected_total<<",\"survivor_opportunities\":"<<survivor_total<<",\"affected_fraction\":"<<(survivor_total?(double)affected_total/survivor_total:0)<<",\"requested_workers\":"<<workers<<",\"observed_workers\":"<<*max_element(observed_team.begin(),observed_team.end())<<"}\n";
    for(int i=0;i<workers;++i)if(observed_team[i])cout<<"TRUNCATION_WORKER "<<i<<' '<<observed_team[i]<<' '<<observed_cpu[i]<<' '<<observed_affinity[i]<<'\n';
    return 0;
}catch(const exception&e){cerr<<e.what()<<'\n';return 2;}}
