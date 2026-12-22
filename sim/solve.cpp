#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
int pc,sh; bool small;
thread_local mt19937_64 rng;
inline double un(){return generate_canonical<double,53>(rng);}
inline double gauss(){return normal_distribution<double>()(rng);}
inline double sq(double x){return x*x;}
template<typename V> string arr(const V& a) {
 ostringstream o;o<<setprecision(10)<<"[";int k=0;for(auto x:a)o<<(k++?",":"")<<x;o<<"]";return o.str();
}
string run(int);
#ifndef REPS
#define REPS 128
#endif
int main(int argc,char**argv){
 if(argc<4)return 1;
 pc=atoi(argv[1]);sh=atoi(argv[2]);small=argc>4;
 int nr=small?2:REPS;
 vector<string> rows(nr);
 string out=argv[3];int finished=0;
 #pragma omp parallel for schedule(dynamic)
 for(int i=0;i<nr;i++){
  long long seed=pc*1000000000LL+sh*1000000+i;
  rng.seed(seed);
  string s=run(i);
  if(s.find(":nan")!=string::npos||s.find(":inf")!=string::npos) abort();
  #pragma omp critical
  {
   rows[i]="{\"seed\":"+to_string(seed)+","+s+"}";
   if(++finished==nr||finished%16==0){
    ofstream f(out+".tmp");f<<"{\"pc\":"<<pc<<",\"shard\":"<<sh<<",\"target\":"<<nr<<",\"replicas\":[";
    int k=0;for(auto& v:rows)if(v.size())f<<(k++?",":"")<<v;
    f<<"]}\n";f.close();if(!f||rename((out+".tmp").c_str(),out.c_str()))abort();
   }
  }
 }
}

using V=array<double,3>;
struct Sample{
 int n;double L,T;vector<V>x;vector<double>a;vector<int>label,where;
 Sample(int side,double t):n(side*side*side),L(side),T(t),x(n),a(n),label(n),where(n){
  for(int i=0;i<n;i++)a[i]=1/sqrt(1-(i+.5)/n*(1-.45*.45));
  double mean=accumulate(a.begin(),a.end(),0.)/n;
  for(auto&u:a)u/=mean;
  for(int i=0;i<n;i++){int m=i;label[i]=i;for(auto&z:x[i]){z=(m%side)+.5;m/=side;}}
  shuffle(label.begin(),label.end(),rng);for(int i=0;i<n;i++)where[label[i]]=i;
 }
 V diff(V v,V u)const{for(int k=0;k<3;k++){v[k]-=u[k];v[k]-=L*nearbyint(v[k]/L);}return v;}
 double d2(V v,V u)const{V w=diff(v,u);return sq(w[0])+sq(w[1])+sq(w[2]);}
 double sigma(int i,int j)const{double u=a[label[i]],v=a[label[j]];return .5*(u+v)*(1-.2*abs(u-v));}
 double pair(int i,int j)const{
  double y=d2(x[i],x[j]);if(y>=6)return 0;
  double r=y/sq(sigma(i,j)),c=1.5625;
  if(r>=c)return 0;
  // C2 cutoff in squared separation
  double u=1/r,z=r/c;
  return sq(u*u*u)-pow(1/1.5625,6)*(28-48*z+21*z*z);
 }
 double local(int i,int skip=-1)const{double v=0;for(int j=0;j<n;j++)if(i!=j&&j!=skip)v+=pair(i,j);return v;}
 double E()const{double v=0;for(int i=0;i<n;i++)for(int j=0;j<i;j++)v+=pair(i,j);return v;}
 double fs(const vector<V>& y,double k)const{
  double s=0;for(int i=0;i<n;i++){double r=0;for(int j=0;j<3;j++)r+=sq(x[i][j]-y[i][j]);r=k*sqrt(r);s+=r<1e-10?1:sin(r)/r;}return s/n;
 }
 double peak() const {
  vector<double>s(14);for(int i=0;i<n;i++)for(int j=0;j<i;j++){
   double r=sqrt(d2(x[i],x[j]));if(r<L/2)for(int k=0;k<14;k++){double q=(5.5+.25*k)*r;s[k]+=sin(q)/q;}
  }return 5.5+.25*(max_element(s.begin(),s.end())-s.begin());
 }
 bool exchange(int i,int j){
  if(i==j)return false;
  double d0=local(i,j)+local(j,i);
  swap(label[i],label[j]);
  if(local(i,j)+local(j,i)-d0 < -T*log(1.-un())){where[label[i]]=i;where[label[j]]=j;return true;}
  swap(label[i],label[j]);return false;
 }
 bool displacement(int i,double step){
  V old=x[i];double e=local(i);
  for(auto&z:x[i])z+=step*(un()-.5);
  if(local(i)-e< -T*log(1.-un()))return true;
  x[i]=old;return false;
 }
 int evolve(int sweeps,double p,const vector<double>*cdf=nullptr,vector<double>*train=nullptr){
  int cnt=0;
  for(int k=0;k<sweeps*n;k++){
   if(un()<p){
    int i=rng()%n,j=rng()%n;
    if(cdf){int m=lower_bound(cdf->begin(),cdf->end(),un())-cdf->begin();i=where[m/n];j=where[m%n];}
    double delta=abs(a[label[i]]-a[label[j]]);int bin=min(15,int(20*delta));
    bool acc=exchange(i,j);
    if(train){(*train)[2*bin]++;(*train)[2*bin+1]+=acc;}
    cnt+=acc;
   }else cnt+=displacement(rng()%n,.12);
  }return cnt;
 }
};
string run(int idx){
 int side=small?4:5+idx%2;
 double T=.065+.025*sh;
 Sample b(side,.5);int n=b.n;
 for(int m=0;m<16;m++){
  b.T=.5*pow(T/.5,(m+1.)/16);
  b.evolve(small?1:500,.25);
 }
 b.evolve(small?2:12000,.25);
 auto ref=b.x;
 ostringstream o;o<<setprecision(11)<<"\"N\":"<<n<<",\"T\":"<<T<<",\"E_ref\":"<<b.E()/n;
 if(pc==1370||pc==1366){
  vector<double> cdf,counts(32);double train=0;
  if(pc==1366){
   auto c=b;double t0=omp_get_wtime();c.evolve(small?2:5000,.4,nullptr,&counts);
   // Fit P(accept|diameter difference) histogram and maximize squared displacement gain.
   double sum=0;for(double a:b.a)for(double z:b.a){
    int j=min(15,int(20*abs(a-z)));
    sum+=.005+400*sq(a-z)*(counts[2*j+1]+1)/(counts[2*j]+2);
    cdf.push_back(sum);
   }for(double&v:cdf)v/=sum;
   train=omp_get_wtime()-t0;o<<",\"train_seconds\":"<<train<<",\"training_counts\":"<<arr(counts);
  }
  double k=b.peak();o<<",\"k\":"<<k<<",\"trials\":[";
  for(int alg=0;alg<(pc==1366?3:2);alg++){
   Sample c=b;double t0=omp_get_wtime();
   double p=pc==1370?(alg?.2:0):(alg==0?.1:.25);
   o<<(alg?",":"")<<"{\"p_swap\":"<<p<<",\"learned\":"<<(alg==2)<<",\"series\":[";
   int last=0;for(int t=1;t<(small?5:130000);t=1+int(1.14*t)){
    int nm=c.evolve(t-last,p,alg==2?&cdf:nullptr);
    o<<(last?",":"")<<"["<<t<<","<<c.fs(ref,k)<<","<<c.E()/n<<","<<double(nm)/((t-last)*n)<<","<<omp_get_wtime()-t0<<"]";last=t;
   }o<<"]}";
  }o<<"]";
 }else if(pc==1855){
  double t1=.085,t2=t1-.01*(1+(idx/2)%4);
  o<<",\"T1\":"<<t1<<",\"T2\":"<<t2<<",\"protocols\":[";
  for(int alg=0;alg<3;alg++){
   Sample c=b;o<<(alg?",":"")<<"[";
   for(int stage=0;stage<3;stage++){
    c.T=alg==2?t2:(alg==0&&stage==1?t2:t1);auto start=c.x;
#ifndef AGE_SWEEPS
#define AGE_SWEEPS 240000
#endif
    int last=0;for(int t=1;t<(small?4:AGE_SWEEPS);t=1+int(1.25*t)){
     c.evolve(t-last,0);o<<(stage||last?",":"")<<"["<<stage<<","<<t<<","<<c.T<<","<<c.E()/n<<","<<c.fs(start,7)<<","<<c.fs(start,14)<<","<<c.fs(ref,7)<<"]";last=t;
    }
   }o<<"]";
  }o<<"]";
 }else if(pc==2603||pc==1521){
  V center{side*.5,side*.5,side*.5};double R=.27*side+.25*((idx/2)%3);
  vector<int> active,bin(n),q(8),count(8);
  for(int i=0;i<n;i++){
   if(pc==1521&&b.d2(b.x[i],center)>R*R)continue;
   active.push_back(i);
   int m=0;for(double u:b.x[i])m=2*m+((u-side*floor(u/side))>=.5*side);bin[i]=m;q[m]++;count[m]++;
  }
  if(active.empty())return o.str()+",\"empty\":true";
  auto Q=[&](int i){return int(b.d2(b.x[i],ref[i])<.09);};
  o<<",\"R\":"<<R<<",\"counts\":"<<arr(count)<<",\"paths\":[";
  // Reversible field-biased tracer overlap dynamics. Field measured in kBT.
  for(int j=0;j<17;j++){
   double h=(j<=8?j:16-j)*.6;int nsw=small?6:6000;
   vector<double>Qavg(8);vector<int>hist(n+1);double cross=-1;int tot=accumulate(q.begin(),q.end(),0);
   for(int t=0;t<nsw;t++){
    for(int k=0;k<(int)active.size();k++){
     int i=active[rng()%active.size()];int z=Q(i);V old=b.x[i];double en=b.local(i);
     for(auto&u:b.x[i])u+=.14*(un()-.5);
     int dq=Q(i)-z;
     if((b.local(i)-en)/T-h*dq< -log(1-un())){tot+=dq;q[bin[i]]+=dq;}else b.x[i]=old;
    }
    if(cross<0&&tot<active.size()*.5)cross=t+1;
    if(t>=nsw/2){hist[tot]++;for(int j=0;j<8;j++)Qavg[j]+=2.*q[j]/nsw;}
   }
   o<<(j?",":"")<<"["<<h<<","<<arr(Qavg)<<","<<arr(hist)<<","<<cross<<"]";
  }o<<"]";
 }else if(pc==3928){
  // Discrete six-direction walk. Exact geometric waiting on the proposal clock.
  o<<",\"chains\":[";
  for(int alg=0;alg<2;alg++){
   Sample c=b;double t0=omp_get_wtime();int attempts=(small?5:6000)*n;int clock=0,checkpoint=n;
   int cnt=0;
   vector<double> w(6*n);double step=.09;
   auto update=[&](int i){
    double en=c.local(i);
    for(int j=0;j<6;j++){
     V old=c.x[i];c.x[i][j/2]+=(j%2?step:-step);
     w[6*i+j]=exp(min(0.,(en-c.local(i))/T));c.x[i]=old;
    }
   };
   if(alg)for(int i=0;i<n;i++)update(i);
   o<<(alg?",":"")<<"[";
   while(clock<attempts){
    int m;bool accept;
    if(alg){
     double a=accumulate(w.begin(),w.end(),0.);
     if(a<=0) break;
     clock+=min(1.e9,1.+floor(log(1.-un())/log1p(-a/(6*n))));
     double z=un()*a;m=0;while(m<6*n-1&&z>=w[m])z-=w[m++];accept=true;
    }else{
     clock++;m=rng()%(6*n);update(m/6);accept=un()<w[m];
    }
    while(checkpoint<clock&&checkpoint<=attempts){o<<(cnt++?",":"")<<"["<<checkpoint<<","<<c.fs(ref,7)<<","<<c.E()/n<<","<<omp_get_wtime()-t0<<"]";checkpoint+=max(1,checkpoint/5);}
    if(accept){
     int i=m/6;V old=c.x[i];c.x[i][m%6/2]+=(m%2?step:-step);
     if(alg)for(int j=0;j<n;j++)if(c.d2(c.x[j],old)<6||c.d2(c.x[j],c.x[i])<6)update(j);
    }
   }o<<"]";
  }o<<"]";
 }
 return o.str();
}
