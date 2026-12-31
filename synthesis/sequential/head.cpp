// Exact incremental validation for a changing cosine-prototype classifier.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace sl {
using std::vector;
using Clock = std::chrono::steady_clock;
enum Mode { Block, Winner, Envelope, Audit };
struct Result {
    int64_t initial, target, hit, views, skipped, columns, calls, built, jumps, ns, init_ns, plan_ns;
};

// Integral dot products, including all partial sums, are exact in float32.
void unit(float* row, int d, bool quantize) {
    double norm = 0;
    for (int j=0;j<d;j++) norm += double(row[j])*row[j];
    if (!std::isfinite(norm)) throw std::invalid_argument("non-finite features");
    if (!norm) return;
    float mul=float((quantize ? 255.0 : 1.0)/std::sqrt(norm));
    for (int j=0;j<d;j++)
        row[j]=quantize ? std::clamp(std::round(mul*row[j]),-63.f,63.f) : mul*row[j];
}

class Experiment {
    const int c, d, r, n, h, shots;
    const int32_t* events;
    vector<float> centers, val, table, weights, scores, samples, labels, best;
    vector<int> expiry, count, next, last;
    Result& rec;
    int built=0;

    void update(int code) {
        auto* mean=centers.data()+code/shots*d;
        auto* input=samples.data()+code*d;
        for(int j=0;j<d;j++) mean[j]+=input[j];
    }
    void materialize(int y, int i) {
        auto* out=weights.data()+i*d;
        std::copy_n(centers.data()+y*d,d,out);
        unit(out,d,true);
    }
    void product(int size, float* target) {
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,size,n,d,1,
                    weights.data(),d,val.data(),d,0,target,n);
        rec.columns+=size;
        rec.calls++;
    }
    // Count rival classes beating each query's true class, breaking ties by ID.
    void rebuild(int y) {
        int a=y*r;
        float* truth=table.data()+y*n+a;
        std::fill_n(count.data()+a,r,0);
        for(int j=0;j<c;j++) {
            if(j==y) continue;
            const auto* rival=table.data()+j*n+a;
            float tie=j<y ? 1.f : 0.f;
            for(int i=0;i<r;i++) count[a+i]+=rival[i]+tie>truth[i];
        }
        std::copy_n(truth,r,labels.data()+a);
    }
    int recount() {
        for(int y=0;y<c;y++) rebuild(y);
        return int(std::count(count.begin(),count.end(),0));
    }
    int replace(int y,const float* score) {
        auto* old=table.data()+y*n;
        // Only group y needs a new threshold. All others see one
        // deletion and one insertion into their set of better rivals.
        for(int i=0;i<y*r;i++)
            count[i]+=int(score[i]>labels[i])-int(old[i]>labels[i]);
        for(int i=(y+1)*r;i<n;i++)
            count[i]+=int(score[i]>=labels[i])-int(old[i]>=labels[i]);
        std::copy_n(score,n,old);
        rebuild(y);
        return int(std::count(count.begin(),count.end(),0));
    }

    // Buy only the last version of each touched class over a certified skip.
    int coalesce(int end) {
        std::fill(last.begin(),last.end(),-1);
        int m=0;
        for(;built<end;built++){
            int id=events[c+built];
            update(id);
            int y=id/shots;
            if(last[y]<0) last[y]=m++;
        }
        for(int y=0;y<c;y++) if(last[y]>=0) materialize(y,last[y]);
        product(m,scores.data());
        for(int y=0;y<c;y++) if(last[y]>=0)
            std::copy_n(scores.data()+last[y]*n,n,table.data()+y*n);
        return recount();
    }

    // Return first checkpoint whose rejection is not implied by retained errors.
    int horizon(int t,int target,int mode) {
        std::fill(next.begin(),next.end(),h+1);
        int left=c;
        for(int a=t;a<h && left;a++) {
            int y=events[c+a]/shots;
            if(next[y]>h) {next[y]=a+1;left--;}
        }
        std::fill(expiry.begin(),expiry.end(),0);
        for(int j=0;j<c;j++){
            const auto* x=table.data()+j*n;
            if(mode==Envelope) {
                int expires=next[j];
                for(int i=0;i<j*r;i++)
                    if(x[i]>labels[i]) expiry[i]=std::max(expiry[i],expires);
                for(int i=(j+1)*r;i<n;i++)
                    if(x[i]>=labels[i]) expiry[i]=std::max(expiry[i],expires);
            } else {
                for(int i=0;i<n;i++)
                    if(j==0 || x[i]>best[i]) {best[i]=x[i];expiry[i]=next[j];}
            }
        }
        for(int i=0;i<n;i++)
            expiry[i]=count[i]==0 ? 0 : std::min(expiry[i],next[i/r]);
        std::nth_element(expiry.begin(),expiry.begin()+target-1,expiry.end());
        return expiry[target-1];
    }
public:
    Experiment(const float* x,const float* v,const int32_t* ids,int classes,int width,
               int rows,int length,int train,int capacity,Result& receipt):
        c(classes),d(width),r(rows),n(c*r),h(length),shots(train),events(ids),
        centers(c*d),val(v,v+n*d),table(c*n),weights(capacity*d),scores(capacity*n),
        samples(x,x+c*shots*d),labels(n),best(n),expiry(n),count(n),next(c),last(c),rec(receipt) {
        vector<float> center(d);
        for(int j=0;j<c;j++){
            if(ids[j]/shots!=j) throw std::invalid_argument("anchor index");
            for(int k=0;k<d;k++) center[k]+=samples[ids[j]*d+k]/c;
        }
        for(int code=0;code<c*shots;code++){
            auto* p=samples.data()+code*d;
            for(int k=0;k<d;k++) p[k]-=center[k];
            unit(p,d,false);
        }
        for(int i=0;i<n;i++){
            auto* p=val.data()+i*d;
            for(int k=0;k<d;k++) p[k]-=center[k];
            unit(p,d,true);
        }
        for(int j=0;j<c;j++) {update(ids[j]);materialize(j,j);}
        product(c,table.data());
        rec.initial=recount();
        rec.hit=-1;
    }

    void run(int gain,int first,int mode,int width,int cutoff,int32_t* trace) {
        int target=std::min<int>(n,rec.initial+gain);
        rec.target=target;
        trace[0]=int(rec.initial);
        auto accept=[&](int t,int hits) {
            rec.views++;
            trace[t]=hits;
            if(hits>=target && rec.hit<0) rec.hit=t;
            return rec.hit>0 && mode!=Audit;
        };
        if(first>1 && accept(first,coalesce(first))) {rec.built=built;return;}
        bool use_calendar=mode==Winner || mode==Envelope;
        while(built<h) {
            if(use_calendar) {
                auto start=Clock::now();
                int jump=horizon(built,target,mode);
                rec.plan_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                if(jump<=built) throw std::logic_error("nonpositive jump");
                if(jump>h) {
                    rec.skipped+=h-built;
                    while(built<h) update(events[c+built++]);
                    break;
                }
                if(jump-built>=cutoff) {
                    rec.skipped+=jump-built-1;
                    rec.jumps++;
                    int hits=coalesce(jump);
                    if(accept(jump,hits)) break;
                    continue;
                }
                use_calendar=false;
            }
            int start=built, size=std::min(h-built,width);
            for(int j=0;j<size;j++) {
                int id=events[c+built++];
                update(id);
                materialize(id/shots,j);
            }
            product(size,scores.data());
            for(int j=0;j<size;j++){
                int t=start+j+1;
                int y=events[c+t-1]/shots;
                int hits=replace(y,scores.data()+j*n);
                if(accept(t,hits)) {rec.built=built;return;}
            }
        }
        rec.built=built;
    }
};
} // namespace sl

extern "C" int evaluate(const float* x,const float* v,const int32_t* ids,int classes,
    int dim,int rows,int length,int shots,int gain,int first,int mode,int width,int cutoff,
    int32_t* trace,sl::Result* out) {
    if(!x || !v || !ids || !out || !trace || classes<2 || classes>256 || rows<1 || rows>200 ||
       dim<1 || dim>2048 || length<1 || shots<2 || shots>64 || length>classes*(shots-1) ||
       width<1 || width>512 || cutoff<1 || mode<0 || mode>3 || first<1 || first>length ||
       gain<1 || gain>classes*rows) return 1;
    for(int i=0;i<classes+length;i++) if(ids[i]<0 || ids[i]>=classes*shots) return 1;
    try {
        if(BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)) return 2;
        auto start=sl::Clock::now();
        *out={};
        sl::Experiment exp(x,v,ids,classes,dim,rows,length,shots,std::max(classes,width),*out);
        out->init_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(sl::Clock::now()-start).count();
        exp.run(gain,first,mode,width,cutoff,trace);
        out->ns=std::chrono::duration_cast<std::chrono::nanoseconds>(sl::Clock::now()-start).count();
        return 0;
    }catch(...){return 3;}
}
