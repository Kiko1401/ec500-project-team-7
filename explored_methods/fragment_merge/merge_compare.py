"""Per-seed final score with rule merges: replace merged datasets' scores in the e2e_final run, report 13-dataset means."""
import json, sys
P = sys.argv[1]
rows = {}
for s in (0, 1, 2):
    b = json.load(open(f'{P}/results/e2e_final/seed{s}/scores_c1.json'))['dataset_scores']
    r = json.load(open(f'{P}/results/merge_rule/seed{s}/scores_c1.json'))['dataset_scores']
    m = {k: r.get(k, v) for k, v in b.items()}
    rows[s] = (b, m)
    print(f'seed {s}: base {sum(b.values())/13:.2f}  merged {sum(m.values())/13:.2f}  gain {(sum(m.values())-sum(b.values()))/13:+.2f}')
for k in json.load(open(f'{P}/results/merge_rule/seed0/scores_c1.json'))['dataset_scores']:
    print(k, ' '.join(f'{rows[s][0][k]:.2f}->{rows[s][1][k]:.2f}' for s in (0, 1, 2)))
