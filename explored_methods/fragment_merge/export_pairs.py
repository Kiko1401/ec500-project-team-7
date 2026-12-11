import sys, json
import pandas as pd
d = pd.read_csv(sys.argv[1]); d = d[(d.pairs > 0) & d.same.notna()]
short = {'pt_brandenburg_british_buckingham': 'pt_brandenburg', 'pt_piazzasanmarco_grandplace': 'pt_piazza',
         'pt_sacrecoeur_trevi_tajmahal': 'pt_sacrecoeur', 'pt_stpeters_stpauls': 'pt_stpeters',
         'imc2023_heritage': 'heritage', 'imc2024_lizard_pond': 'lizard', 'imc2024_dioscuri_baalshamin': 'dioscuri',
         'imc2023_theather_imc2024_church': 'theater', 'imc2023_haiper': 'haiper'}
out = [dict(ds=short.get(r.dataset, r.dataset), pair=r.a.replace('cluster', 'c') + '-' + r.b.replace('cluster', 'c'),
            m=int(r.maxinl), d=round(r.strong_norm, 2), same='same' if str(r.same) == 'True' else 'different')
       for r in d.itertuples()]
print(len(out)); print(json.dumps(out, separators=(',', ':')).replace('"', "'"))
