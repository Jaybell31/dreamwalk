// Independent reconstruction of exhaustive exceptional-index CRT interval join.
// Uses rickyc/Lee structural law and exact local condition. No source from Lee wheel.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
using U=__uint128_t; using I=__int128_t; using W=uint64_t;
const U MAXU=~(U)0;
std::string dec(U a){std::string s;do{s.push_back('0'+a%10);a/=10;}while(a);std::reverse(s.begin(),s.end());return s;}
U parse(std::string a){U x=0;for(char c:a){assert(c>='0'&&c<='9');assert(x<=(MAXU-(c-'0'))/10);x=10*x+c-'0';}return x;}
W mulmod(W a,W b,W m){return (U)a*b%m;}
W inv(W a,W m){I r=m,s=a,t=0,u=1;while(s){I q=r/s;I z=r-q*s;r=s;s=z;z=t-q*u;t=u;u=z;}assert(r==1);I x=t%(I)m;if(x<0)x+=m;assert(mulmod(a,(W)x,m)==1);return x;}
W power(W p,int h){W q=1;while(h--){assert(q<=UINT64_MAX/p);q*=p;}return q;}
struct Mod{W p,q,exc;std::vector<W> allowed;std::vector<unsigned char> ordinary;double rank;};
std::vector<int> primes(int k){std::vector<int> a;for(int p=2;p<=k;p++){bool ok=true;for(int d=2;d*d<=p;d++)if(p%d==0){ok=false;break;}if(ok)a.push_back(p);}return a;}
std::vector<W> pows(int p,int k){std::vector<W> a;for(W q=p;q<=(W)k;q*=p)a.push_back(q);return a;}
U vf(U n,int p){U s=0;while(n){n/=p;s+=n;}return s;}
int direct(U n,int k,const std::vector<int>& ps){int bad=-1;for(int p:ps){U c=vf(n,p)-vf(n-k,p)-vf(k,p);U q=1;bool ov=false;for(U z=0;z<=c;z++){if(q>n/(W)p){ov=true;break;}q*=p;}if(ov)continue;U count=n/q-(n-k)/q;if(count>1)return -2;if(count==1){int j=(int)(n%q);assert(j<k);if(bad!=-1&&bad!=j)return -2;bad=j;}}return bad;}
struct Group{W m=1,count=1;std::vector<int> ids;};
bool add(Group&g,const Mod& x,int i){if(g.m>(W(INT64_MAX))/x.q||g.count>10000000/x.allowed.size())return false;g.m*=x.q;g.count*=x.allowed.size();g.ids.push_back(i);return true;}
std::vector<W> build(const Group& g,const std::vector<Mod>& m){W A=1;std::vector<W> cur{0};for(int i:g.ids){const auto& x=m[i];W v=inv(A%x.q,x.q);std::vector<W> n;n.reserve(cur.size()*x.allowed.size());for(W a:cur)for(W b:x.allowed){W z=(b+x.q-a%x.q)%x.q;n.push_back(a+A*mulmod(z,v,x.q));}A*=x.q;cur.swap(n);}assert(A==g.m&&cur.size()==g.count);return cur;}
int main(int argc,char**argv){
 if(argc!=3){std::cerr<<"usage k candidate_upper\n";return 2;}int k=atoi(argv[1]);U N=parse(argv[2]);if(k<3||k>500||N<2*k||N>=((U)1<<120))return 2;
 auto ps=primes(k);int endpoint=direct(N,k,ps);if(endpoint<0){std::cerr<<"Invalid endpoint\n";return 3;}
 U grand=0;bool incomplete=false;
 for(int e=0;e<k;e++){
  W D=1;std::vector<Mod> ms;
  for(int p:ps){auto qs=pows(p,k);int d=0,u=0;for(W q:qs){d+=(W)e%q>=(W)k%q;u+=q<=(W)std::max(e,k-1-e);}W q=qs.back(),ex=d?power(p,u+d):0;
    if(k%p==0){assert(ex&&D<=UINT64_MAX/ex);D*=ex;continue;}
    Mod x{(W)p,q,ex,{},{},0};x.ordinary.resize(q);
    for(W r=0;r<q;r++){bool ok=true;for(W v:qs)if(r%v>=(W)k%v){ok=false;break;}x.ordinary[r]=ok;if(ok|| (d&&r==(W)e%q))x.allowed.push_back(r);}
    assert(!x.allowed.empty());x.rank=log((double)x.allowed.size())/log((double)q);ms.push_back(std::move(x));
  }
  assert(D>0&&D%(W)k==0);
  U L=(2*k-e+D-1)/D, T=(N-1-e)/D;if(L>T){std::cout<<"e "<<e<<" empty\n";continue;} if(T-L<100000){ for(U t=L;t<=T;t++){U n=e+(U)D*t;if(direct(n,k,ps)==e){std::cout<<"SMALLER "<<dec(n)<<" e "<<e<<std::endl;return 5;}} grand+=T-L+1;std::cout<<"e "<<e<<" direct "<<dec(T-L+1)<<std::endl;continue;}
  // Affine transform to t residue; original ordinary masks kept for exact final check.
  for(auto& x:ms){W v=inv(D%x.q,x.q);for(auto& a:x.allowed)a=mulmod((a+x.q-(W)e%x.q)%x.q,v,x.q);}
  std::sort(ms.begin(),ms.end(),[](auto&a,auto&b){return a.rank<b.rank;});
  Group a,b,ba,bb;long double best=1e300;bool found=false;
  for(int i=0;i<(int)ms.size();i++){
    bool ok;if(a.count<=b.count){ok=add(a,ms[i],i);if(!ok)ok=add(b,ms[i],i);}else{ok=add(b,ms[i],i);if(!ok)ok=add(a,ms[i],i);}
    if(!ok)continue;
    if((U)a.m*b.m>T&&a.m>1&&b.m>1){
      long double joins=(long double)T/(long double)((U)a.m*b.m)*(long double)a.count*b.count;
      long double cost=(long double)a.count+b.count*(1+log2((long double)b.count)/12)+6*joins;
      if(cost<best){best=cost;ba=a;bb=b;found=true;}
    }
  }
  if(!found){std::cerr<<"NO SAFE PLAN e="<<e<<"\n";incomplete=true;break;}
  a=ba;b=bb;assert((U)a.m*b.m>T);
  auto aa=build(a,ms),bs=build(b,ms);W v=inv(a.m%b.m,b.m);for(W& x:bs)x=mulmod(x,v,b.m);std::sort(bs.begin(),bs.end());
  U joins=0,finals=0;
  std::vector<int> order,chosen(ms.size(),0);for(int i:a.ids)chosen[i]=1;for(int i:b.ids)chosen[i]=1;for(int v=0;v<2;v++)for(int i=0;i<(int)ms.size();i++)if(chosen[i]==v)order.push_back(i);
  auto valid=[&](U n){for(int i:order){const auto& x=ms[i];W r=n%x.q;if(x.ordinary[r])continue;if(!x.exc||(n-e)%x.exc!=0)return false;}return true;};
  for(W x:aa){if((U)x>T)continue;U lo=(L>x?(L-x+a.m-1)/a.m:0),hi=(T-x)/a.m;if(lo>hi)continue;assert(hi<b.m);
    W h=mulmod(x%b.m,v,b.m), l=(U(h)+lo)%b.m, r=(U(h)+hi)%b.m;
    auto scan=[&](W l,W r){auto it=std::lower_bound(bs.begin(),bs.end(),l),end=std::upper_bound(bs.begin(),bs.end(),r);for(;it!=end;++it){W w=(U(*it)+b.m-h)%b.m;assert((U)w>=lo&&(U)w<=hi);U t=x+(U)a.m*w,n=e+(U)D*t;assert(n>=2*k&&n<N);joins++;if(valid(n)){finals++;int u=direct(n,k,ps);if(u==e){std::cout<<"SMALLER "<<dec(n)<<" e "<<e<<std::endl;return true;}std::cerr<<"CHECKER DISAGREEMENT "<<dec(n)<<"\n";exit(4);}}return false;};
    if(l<=r){if(scan(l,r))return 5;}else{if(scan(l,b.m-1)||scan(0,r))return 5;}
  }
  grand+=joins;std::cout<<"e "<<e<<" D "<<D<<" A "<<a.m<<" B "<<b.m<<" na "<<aa.size()<<" nb "<<bs.size()<<" joins "<<dec(joins)<<" valid "<<dec(finals)<<std::endl;
 }
 if(incomplete)return 6;
 std::cout<<"MINIMUM "<<k<<" "<<dec(N)<<" e "<<endpoint<<" all "<<k<<" indices joined "<<dec(grand)<<std::endl;
}
