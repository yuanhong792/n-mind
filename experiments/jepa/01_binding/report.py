"""Build a single local report with frozen JEPA inference (no network)."""
from pathlib import Path
import base64,json,csv,sys
import numpy as np
from stories import ROOT,CFG,WORDS
folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results'
summary=json.loads((folder/'summary.json').read_text(encoding='utf8'))
scores=summary['scores']
weights={}
for seed in CFG['seeds']:
    with np.load(folder/'weights'/('jepa_'+str(seed)+'.npz'),allow_pickle=False) as f:
        weights[str(seed)]={k:base64.b64encode(a.astype('<f4').tobytes()).decode()
                            for k,a in f.items() if k!='C'}
pairs=[('held_base','held_swap'),('held_go','held_wish'),('6a','6b'),('9a','9b')]
include=set(k for pair in pairs for k in pair)
groups={k:[] for k in include}
import gzip
examples_file=folder/'examples.csv'
source=(examples_file.open(encoding='utf-8-sig') if examples_file.exists()
        else gzip.open(folder/'examples.csv.gz','rt',encoding='utf-8-sig'))
with source as f:
    for r in csv.DictReader(f):
        if r['case'] in include and int(r['row_1based'])<=32:
            groups[r['case']].append([r['text'],r['gold']])
examples=[list(zip(groups[a],groups[b])) for a,b in pairs]
names={'ce':'直接预测城市','ce_jepa':'城市预测 + JEPA','ce_permuted':'城市预测 + 打乱目标',
       'jepa':'仅 JEPA 损失','permuted':'仅打乱表征目标','rule_first_go':'手写规则 · 取首次移动'}
metrics=['held_swap_pair','held_change_pair','held_long','move_twice','order_6_pair']
rows=[]
for k,t in names.items():
    row='<tr class="'+('chosen' if k=='jepa' else 'rule' if k=='rule_first_go' else '')+'"><th>'+t+'</th>'
    for m in metrics:
        z=scores[k][m]
        row+=f'<td title="{z["correct"]} / {z["n"]}">{z["mean_pct"]:.2f}%</td>'
    rows.append(row+'</tr>')
doc=(ROOT/'template.html').read_text(encoding='utf8')
for key,v in [('WEIGHTS',weights),('WORDS',WORDS),('EXAMPLES',examples)]:
    doc=doc.replace('@'+key+'@',json.dumps(v,ensure_ascii=False,separators=(',',':')))
doc=doc.replace('@ROWS@','\n'.join(rows))
out=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'JEPA_中文实验.html'
out.write_text(doc,encoding='utf8')
print(out,out.stat().st_size)
