"""Run the 24-city model on a new sentence sequence, offline."""
from run import *
from stories import WORDS
parser=argparse.ArgumentParser(description='JEPA 中文受控微型世界。固定六字句，见 README.md。')
parser.add_argument('text',nargs='?',default='小张住在济南。宁波住着小刚。天津住着小雨。小张去了合肥。小雨想去昆明。小张去了沈阳。小张现在在哪？')
parser.add_argument('--arm',choices=CFG['arms'],default='jepa')
parser.add_argument('--seed',type=int,choices=CFG['seeds'],default=11)
parser.add_argument('--folder',type=Path,default=ROOT/'results')
args=parser.parse_args()
try:
    x,q=parse(args.text)
except (KeyError,ValueError) as e:
    sys.exit('请检查句式和词表。'+str(e))
if not (q[0]<24 and q[1]==52 and q[2]==53):
    sys.exit('问句格式应为“小明现在在哪？”')
for a,b,c in x:
    if not ((a<24 and b in (48,50,51) and 24<=c<48) or (24<=a<48 and b==49 and c<24)):
        sys.exit('句式不在实验范围内，见 README.md。')
with np.load(args.folder/'weights'/f'{args.arm}_{args.seed}.npz',allow_pickle=False) as f:
    p=dict(f)
ans,att=predict(p,p.pop('ema'),x[None],q[None],args.arm)
print(args.arm,args.seed,show(x,q))
print('预测城市',CN[ans[0]])
print('各句注意力权重（仅说明加权汇总，不等于因果解释）')
for a,s in zip(att[0],x):
    print(f'{a:8.3%}', ''.join(CN[s]))
