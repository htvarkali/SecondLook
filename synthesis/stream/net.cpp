// Dyadic two-layer classifier and exact validation policies. See PROTOCOL.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Vec = std::vector<double>;
using Ids = std::vector<int>;
using Blas = void (*)(int,int,int,int64_t,int64_t,int64_t,double,const double*,
                      int64_t,const double*,int64_t,double,double*,int64_t);
constexpr int B=8, H=128;
constexpr double U=1048576, V=262144, A=16384;
int64_t elapsed(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
}

struct Run {
    int n,d,c,steps,stride,goal,block,window,rank_step,start,force_full;
    Blas linux_blas;
    int64_t *stats;
    void gemm(int m,int k,int p,const double *x,const double *y,double *out,
              bool tx=false,bool ty=false,bool plus=false,int pitch=0) const {
        int dx=pitch?pitch:(tx?m:k), dy=ty?k:p;
#ifdef __APPLE__
        cblas_dgemm(CblasRowMajor,tx?CblasTrans:CblasNoTrans,ty?CblasTrans:CblasNoTrans,
                    m,p,k,1,x,dx,y,dy,plus?1:0,out,p);
#else
        linux_blas(101,tx?112:111,ty?112:111,m,p,k,1,x,dx,y,dy,plus?1:0,out,p);
#endif
    }
    void forward(int rows,const double *z,const Vec& v,double *a,double *y) const {
        for (int i=0;i<rows*H;++i)
            a[i]=std::nearbyint(std::clamp(z[i]/4096.,0.,8*A));
        gemm(rows,H,c,a,v.data(),y);
    }

    void execute(const double *train,const int32_t *ty,const double *panel,
                 const int32_t *labels,const double *w0,const double *v0,
                 int32_t *counts,double *trace) const {
        const int tiles=(n+block-1)/block;
        Vec w(w0,w0+d*H), v(v0,v0+H*c);
        Vec z(B*H),a(B*H),logits(B*c),dv(H*c),updates(steps*B*H);
        Vec x, cache(window?n*H:0), gram(window?n*window*B:0);
        Vec scratch(block*H),act(block*H),out(block*c),margin(rank_step?n:0);
        Ids age(tiles), from(tiles), order(n);
        std::iota(order.begin(),order.end(),0);
        const double* data=panel;
        for (int t=1;t<=steps;++t) {
            const double* batch=train+(t-1)*B*d;
            auto g=updates.data()+(t-1)*B*H;
            gemm(B,d,H,batch,w.data(),z.data());
            forward(B,z.data(),v,a.data(),logits.data());
            for (int i=0;i<B;++i) {
                auto row=logits.data()+i*c;
                double hi=*std::max_element(row,row+c), den=0;
                for (int j=0;j<c;++j) den+=(row[j]=std::exp((row[j]-hi)/(A*V)));
                for (int j=0;j<c;++j) row[j]/=den;
                row[ty[(t-1)*B+i]]-=1;
            }
            gemm(B,c,H,logits.data(),v.data(),g,false,true);
            for (int j=0;j<B*H;++j)
                g[j]=(z[j]>0 && z[j]<4096*8*A)?
                    std::clamp(std::round(-U*g[j]/(64*B*V)),-U,U):0;
            gemm(H,B,c,a.data(),logits.data(),dv.data(),true);
            for (int j=0;j<H*c;++j)
                v[j]=std::clamp(std::round(v[j]-(0.0625*V/(A*B))*dv[j]),-8*V,8*V);
            gemm(d,B,H,batch,g,w.data(),true,false,true);
            if (t%stride || t<start) continue;

            const bool sort_now=t==rank_step;
            int mistakes=0,seen=0;
            ++stats[2];
            for (int k=0;k<tiles;++k) {
                int i=k*block, m=std::min(block,n-i), lag=(t-age[k])*B;
                const double* rows=data+i*d;
                double* h=window?cache.data()+i*H:scratch.data();
                if (!window || !age[k] || lag>window*B || lag*(d+H)>=d*H) {
                    gemm(m,d,H,rows,w.data(),h);
                    stats[4]+=m;
                } else {
                    double* cross=gram.data()+i*window*B;
                    if (!from[k] || age[k]<from[k] || t>from[k]+window) {
                        from[k]=age[k];
                        const int width=std::min(steps-from[k],window)*B;
                        gemm(m,d,width,rows,train+from[k]*B*d,cross,false,true);
                        stats[5]+=m*width;
                    }
                    int pitch=std::min(steps-from[k],window)*B;
                    gemm(m,lag,H,cross+(age[k]-from[k])*B,updates.data()+age[k]*B*H,
                         h,false,false,true,pitch);
                    stats[6]+=m*lag;
                }
                age[k]=t;
                forward(m,h,v,act.data(),out.data());
                for (int j=0;j<m;++j) {
                    auto row=out.data()+j*c;
                    int id=order[i+j], truth=labels[id];
                    int pred=int(std::max_element(row,row+c)-row);
                    mistakes+=pred!=truth;
                    if (sort_now) {
                        double rival=-1e100;
                        for(int l=0;l<c;++l) if(l!=truth) rival=std::max(rival,row[l]);
                        margin[id]=row[truth]-rival;
                    }
                    if (trace) std::copy_n(row,c,trace+((t-1)*n+id)*c);
                }
                seen+=m;
                if (!sort_now && !force_full && mistakes>n-goal) break;
            }
            stats[3]+=seen;
            counts[t-1]=seen==n?n-mistakes:-2;
            if (mistakes<=n-goal) {
                stats[1]=t;
                stats[8]=n-mistakes;
                return;
            }
            if (sort_now && t<steps) {
                auto before=Clock::now();
                std::sort(order.begin(),order.end(),[&](int i,int j){
                    return margin[i]==margin[j]?i<j:margin[i]<margin[j];
                });
                x.resize(n*d);
                Vec permuted(cache.size());
                for (int i=0;i<n;++i) {
                    std::copy_n(panel+order[i]*d,d,x.data()+i*d);
                    if (window) std::copy_n(cache.data()+order[i]*H,H,permuted.data()+i*H);
                }
                data=x.data();
                cache.swap(permuted);
                std::fill(from.begin(),from.end(),0);
                stats[7]=elapsed(before);
            }
        }
    }
};
} // namespace

// The Python boundary validates all dimensions, labels and integer ranges.
extern "C" int run8(const double *train,const int32_t *ty,const double *panel,
                    const int32_t *labels,const double *w,const double *v,
                    const int32_t *cfg,int64_t *stats,int32_t *counts,double *trace,Blas blas) {
    auto tick=Clock::now();
    Run run{cfg[0],cfg[1],cfg[2],cfg[3],cfg[4],cfg[5],cfg[6],cfg[7],cfg[8],cfg[9],cfg[10],blas,stats};
    try { run.execute(train,ty,panel,labels,w,v,counts,trace); }
    catch (...) { return -1; }
    stats[0]=elapsed(tick);
    return 0;
}
