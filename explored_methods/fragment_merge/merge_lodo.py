"""Leave-one-dataset-out check of the merge rule (maxinl >= T1 and strong_norm < T2)."""
import sys, itertools
import pandas as pd
d = pd.read_csv(sys.argv[1]); d = d[d.same.notna()]; d['same'] = d.same.astype(bool)
T1s, T2s = [40, 60, 80, 100, 150, 200, 300], [1, 2, 3, 4.5, 6, 8, 12]
def gain(x, t1, t2):
    h = x[(x.maxinl >= t1) & (x.strong_norm < t2)]
    return h.same.sum() - 5 * (~h.same).sum()
tot_t = tot_f = 0
for ds in sorted(d.dataset.unique()):
    tr, te = d[d.dataset != ds], d[d.dataset == ds]
    t1, t2 = max(itertools.product(T1s, T2s), key=lambda t: (gain(tr, *t), t[0], -t[1]))
    h = te[(te.maxinl >= t1) & (te.strong_norm < t2)]
    tot_t += h.same.sum(); tot_f += (~h.same).sum()
    print(f'{ds:36s} T1={t1:4d} T2={t2:4} held-out hits true={h.same.sum()} false={(~h.same).sum()} / true pairs {te.same.sum()}')
print('total held-out: true', tot_t, 'false', tot_f)
