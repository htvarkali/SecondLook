// Additional private methods of sl::Experiment. See segments.py for assembly.
// Bound hits during any number of updates to y. A static row gains only
// if the sole better rival was y. Rank drops the rival identity test.
int possible(int y, bool identity) const {
    const float* rival=table.data()+y*n;
    int allowed=r;
    if(!identity) {
        for(int i=0;i<y*r;i++) allowed+=count[i]<=1;
        for(int i=(y+1)*r;i<n;i++) allowed+=count[i]<=1;
    } else {
        for(int i=0;i<y*r;i++) allowed+=count[i]<=int(rival[i]>labels[i]);
        for(int i=(y+1)*r;i<n;i++) allowed+=count[i]<=int(rival[i]>=labels[i]);
    }
    return allowed;
}

// Consume only provably subthreshold runs and singleton updates. Products
// at their right endpoints use the same BLAS call as the dense control.
// On the first unresolved gap restore the precise state before that run.
bool segments(int target,int mode,int width,int32_t* trace) {
    int changes=1;
    for(int t=1;t<h;t++) changes+=events[c+t]/shots!=events[c+t-1]/shots;
    if(changes*2>h) return false;
    vector<int> ends(width);
    vector<float> backup(centers.size());
    while(built<h) {
        int start=built, block=0;
        std::copy(centers.begin(),centers.end(),backup.begin());
        while(block<width && built<h) {
            int y=events[c+built]/shots;
            do {update(events[c+built++]);} while(built<h && events[c+built]/shots==y);
            ends[block]=built;
            materialize(y,block++);
        }
        product(block,scores.data());
        int previous=start;
        for(int j=0;j<block;j++) {
            int y=events[c+previous]/shots;
            if(ends[j]-previous>1) {
                auto now=Clock::now();
                int bound=possible(y,mode==5);
                rec.plan_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-now).count();
                if(bound>=target) {
                    centers.swap(backup);
                    for(built=start;built<previous;built++) update(events[c+built]);
                    return false;
                }
                rec.skipped+=ends[j]-previous-1;
                rec.jumps++;
            }
            int hits=replace(y,scores.data()+j*n);
            trace[ends[j]]=hits;
            rec.views++;
            if(hits>=target) {
                rec.hit=ends[j];
                return true;
            }
            previous=ends[j];
        }
    }
    return true;
}
