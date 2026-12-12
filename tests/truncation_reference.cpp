// Independent exact induced-subgraph weighted peeling reference.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>
using namespace std;
int main(int argc,char**argv){
 if(argc!=6){cerr<<"graph output poly|exp rate H(0=full)\n";return 2;}
 auto start=chrono::steady_clock::now();
 ifstream in(argv[1]); if(!in)return 3;
 set<long long> nodes;set<pair<long long,long long>> edges; string line;
 while(getline(in,line)){if(line.empty()||line[0]=='#')continue;istringstream s(line);long long a,b;if(!(s>>a>>b))continue;nodes.insert(a);nodes.insert(b);if(a!=b)edges.insert(minmax(a,b));}
 vector<long long> ids(nodes.begin(),nodes.end());int n=ids.size();map<long long,int> ix;for(int i=0;i<n;i++)ix[ids[i]]=i;
 vector<vector<int>> adj(n);for(auto [a,b]:edges){adj[ix[a]].push_back(ix[b]);adj[ix[b]].push_back(ix[a]);}
 int H=stoi(argv[5]);if(!H)H=n;double rate=stod(argv[4]);string family=argv[3];
 vector<long double>w(n+1);for(int d=1;d<=n;d++)w[d]=d>H?0:(family=="poly"?powl((long double)d,-rate):powl((long double)rate,1-d));
 vector<char> active(n,1);vector<int>dist(n,-1),q(n);vector<long double> score(n),core(n);
 long long bfs_count=0;
 auto bfs=[&](int source){++bfs_count;fill(dist.begin(),dist.end(),-1);int count=1;q[0]=source;dist[source]=0;long double result=0;
  for(int h=0;h<count;h++){int u=q[h];if(dist[u]==H)continue;for(int v:adj[u])if(active[v]&&dist[v]<0){dist[v]=dist[u]+1;q[count++]=v;}}
  // Histogram summation avoids traversal-dependent floating point tie noise.
  vector<int> histogram(min(H,n)+1);for(int j=1;j<count;j++)histogram[dist[q[j]]]++;
  for(int d=1;d<(int)histogram.size();d++)result+=histogram[d]*w[d];
  return pair<long double,int>(result,count);
 };
 using Item=pair<long double,int>;priority_queue<Item,vector<Item>,greater<Item>> heap;
 for(int i=0;i<n;i++){score[i]=bfs(i).first;heap.push({score[i],i});}
 auto initialized=chrono::steady_clock::now();long double threshold=0;
 for(int removed=0;removed<n;){auto [s,u]=heap.top();heap.pop();if(!active[u]||s!=score[u])continue;
  threshold=max(threshold,s);core[u]=threshold;
  int count=bfs(u).second;vector<int> affected(q.begin()+1,q.begin()+count);active[u]=0;++removed;
  for(int v:affected){score[v]=bfs(v).first;heap.push({score[v],v});}
 }
 auto end=chrono::steady_clock::now();ofstream out(argv[2]);if(!out)return 4;out<<setprecision(18);for(int i=0;i<n;i++)out<<ids[i]<<" "<<core[i]<<"\n";
 rusage usage;getrusage(RUSAGE_SELF,&usage);
 cout<<setprecision(12)<<"{\"n\":"<<n<<",\"m\":"<<edges.size()<<",\"initialization_seconds\":"<<chrono::duration<double>(initialized-start).count()<<",\"peeling_seconds\":"<<chrono::duration<double>(end-initialized).count()<<",\"algorithm_seconds\":"<<chrono::duration<double>(end-start).count()<<",\"peak_rss_kib\":"<<usage.ru_maxrss<<",\"bfs_count\":"<<bfs_count<<"}\n";
}
