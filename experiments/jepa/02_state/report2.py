"""Bundle the two frozen model families for offline JS inference."""
from indirect import *
import base64
def make_page(folder,out):
    blobs={}
    for arm in ['state_original','indirect']:
        for s in CFG['seeds']:
            p,e=network(arm,s,folder)
            blobs[arm+str(s)]={k:base64.b64encode(v.astype('<f4').tobytes()).decode('ascii') for k,v in dict(p,ema=e).items()}
    with np.load(folder/'indirect.npz',allow_pickle=False) as f:
        cases=[[f[k][i].tolist() for k in ['a','b','alt']] for i in range(24)]
        people=f['people'][:24].tolist()
        gold=[[f[k][i].tolist() for k in ['y','z','yalt']] for i in range(24)]
    doc=(ROOT/'state_template.html').read_text(encoding='utf8')
    for name,obj in [('weights',blobs),('vocab',WORDS2),('cases',cases),('people',people),('gold',gold)]:
        doc=doc.replace('@'+name+'@',json.dumps(obj,ensure_ascii=False,separators=(',',':')))
    out.write_text(doc,encoding='utf8')
    print(out, out.stat().st_size)
if __name__=='__main__':
    make_page(ROOT/'results',ROOT/'JEPA_连续状态实验.html')
