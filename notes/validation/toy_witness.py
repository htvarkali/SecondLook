"""Small-grid check of the disclosure formula using extremal completions.
Finite examples only. No project or measurement files used.
"""
from itertools import product, combinations
from fractions import Fraction as F
cases = 0
seen=set()
def subsets(xs):
    return [p for k in range(len(xs)+1) for p in combinations(xs,k)]
def run():
    global cases
    for H in (3,4,5):
        for inner in subsets(range(1,H)):
            g = [0,*inner,H]
            if not inner: continue
            plans=[[0,*s,H] for s in subsets(range(1,H))]
            for h in product((1,2),repeat=len(inner)):
                for m in (0,1,3,6):
                    hits=[t for t,n in zip(inner,h) for _ in range(n)]+[H+1]*m
                    for v in [F(1,3),F(1,2),F(2,3),F(1),F(3,2),F(2)]:
                        req={}
                        good=True
                        for i,t in enumerate(inner):
                            d=v*sum(u>t for u in hits)-(g[i+2]-t)*h[i]
                            if d<=0: continue
                            k=1
                            while k*(1+v)<d:k+=1
                            if d>h[i] or k>h[i] or any((t+j) not in g for j in range(1,max(2,k)+1)):
                                good=False
                                break
                            req[t]=k
                        if not good or not req: continue
                        # Reveal all real negative cells in chosen witness. Return true on every unknown.
                        cells=[(i,t+1) for t,k in req.items() for i in [j for j,u in enumerate(hits) if u==t][:k]]
                        if len(cells)>4:continue
                        def objective(plan,disclosed):
                            work=success=0
                            for i,t in enumerate(hits):
                                for j,z in enumerate(plan,1):
                                    if z>=t and (i,z) not in disclosed:
                                        success+=1
                                        break
                                work+=z*v.denominator+j*v.numerator
                            return F(work,success) if success else float('inf')
                        goal=objective(g,[])
                        assert all(objective(p,cells)>=goal for p in plans)
                        for t,k in req.items():
                            relevant=[(i,u) for i,x in enumerate(hits) if t==x for u in range(t+1,H+1)]
                            for n in range(k):
                                for reads in combinations(relevant,n):
                                    assert objective([u for u in g if u!=t],reads)<goal
                        cases+=1
                        seen.add(tuple(req.values()))
    print('Synthetic grids with at least one deficit satisfying the conditions:',cases)
    print('Witness requirements represented:',sorted(seen))
if __name__=='__main__':run()
