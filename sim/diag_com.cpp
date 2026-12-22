#include <bits/stdc++.h>
using namespace std;
mt19937_64 rng;
inline double un(){return generate_canonical<double,53>(rng);}
inline double sq(double x){return x*x;}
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
  double u=1/r,z=r/c;
  return sq(u*u*u)-pow(1/1.5625,6)*(28-48*z+21*z*z);
 }
 double local(int i,int skip=-1)const{double v=0;for(int j=0;j<n;j++)if(i!=j&&j!=skip)v+=pair(i,j);return v;}
 double E()const{double v=0;for(int i=0;i<n;i++)for(int j=0;j<i;j++)v+=pair(i,j);return v;}
 V cm()const{V c{0,0,0};for(int i=0;i<n;i++)for(int k=0;k<3;k++)c[k]+=x[i][k];for(int k=0;k<3;k++)c[k]/=n;return c;}
 double fs(const vector<V>& y,double k,bool sub_cm=false)const{
  V dc{0,0,0};
  if(sub_cm){for(int i=0;i<n;i++)for(int d=0;d<3;d++)dc[d]+=x[i][d]-y[i][d];for(int d=0;d<3;d++)dc[d]/=n;}
  double s=0;for(int i=0;i<n;i++){double r=0;for(int j=0;j<3;j++)r+=sq(x[i][j]-y[i][j]-dc[j]);r=k*sqrt(r);s+=r<1e-10?1:sin(r)/r;}return s/n;
 }
 double msd(const vector<V>& y,bool sub_cm=false)const{
  V dc{0,0,0};
  if(sub_cm){for(int i=0;i<n;i++)for(int d=0;d<3;d++)dc[d]+=x[i][d]-y[i][d];for(int d=0;d<3;d++)dc[d]/=n;}
  double s=0;for(int i=0;i<n;i++)for(int j=0;j<3;j++)s+=sq(x[i][j]-y[i][j]-dc[j]);return s/n;
 }
 bool exchange(int i,int j){
  if(i==j)return false;double d0=local(i,j)+local(j,i);swap(label[i],label[j]);
  if(local(i,j)+local(j,i)-d0<-T*log(1.-un())){where[label[i]]=i;where[label[j]]=j;return true;}
  swap(label[i],label[j]);return false;
 }
 bool displacement(int i,double step){
  V old=x[i];double e=local(i);for(auto&z:x[i])z+=step*(un()-.5);
  if(local(i)-e<-T*log(1.-un()))return true;x[i]=old;return false;
 }
 std::pair<long long,double> evolve(int sweeps,double p){
  long long cnt=0;double sum_dr2=0;
  for(int k=0;k<sweeps*n;k++){
   if(un()<p){int i=rng()%n,j=rng()%n;cnt+=exchange(i,j);}
   else{int i=rng()%n;V old=x[i];if(displacement(i,.12)){cnt++;sum_dr2+=sq(x[i][0]-old[0])+sq(x[i][1]-old[1])+sq(x[i][2]-old[2]);}}
  }return {cnt,sum_dr2};
 }
};
int main(){
 for(int side:{5,6}){
  for(int sh:{0}){
   long long seed=1855000000000LL+sh*1000000+(side==5?0:1);
   rng.seed(seed);
   double Tprep=0.065+0.025*sh;
   Sample b(side,0.5);
   for(int m=0;m<16;m++){b.T=.5*pow(Tprep/.5,(m+1.)/16);b.evolve(500,.25);}
   b.evolve(12000,.25);
   Sample c=b; c.T=0.085; auto start=c.x; V cm0=c.cm();
   double acc=0, dr2=0; int last=0;
   cout << "# side=" << side << " N=" << c.n << " Tprep=" << Tprep << " T1=0.085 E_ref=" << b.E()/b.n << "\n";
   for(int t=1;t<30000;t=1+int(1.25*t)){
    auto [ac,sd]=c.evolve(t-last,0); acc+=ac; dr2+=sd; last=t;
    if(t==93||t==887||t==2711||t==8278||t==16171||t==25268){
     V cm1=c.cm(); double cm_d2=sq(cm1[0]-cm0[0])+sq(cm1[1]-cm0[1])+sq(cm1[2]-cm0[2]);
     cout << "t=" << setw(5) << t << " E=" << fixed << setprecision(5) << c.E()/c.n
          << " acc=" << setprecision(4) << acc/(double(t)*c.n)
          << " dCM2=" << cm_d2 << " N*dCM2/t=" << c.n*cm_d2/t
          << " MSD_raw=" << c.msd(start,false) << " MSD_rel=" << c.msd(start,true)
          << " Fs7_raw=" << c.fs(start,7,false) << " Fs7_rel=" << c.fs(start,7,true)
          << " Fs14_raw=" << c.fs(start,14,false) << " Fs14_rel=" << c.fs(start,14,true) << "\n";
    }
   }
  }
 }
}
