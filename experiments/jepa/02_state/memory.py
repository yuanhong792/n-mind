"""A state-only interface. .bin snapshots contain just 1024 float32 values."""
from indirect import *
def main():
    a=argparse.ArgumentParser(description='每次读一条中文陈述，使用 4 KiB 记忆。')
    a.add_argument('--model',choices=['indirect','state_original','state_repeat'],default='indirect')
    a.add_argument('--seed',type=int,choices=CFG['seeds'],default=11)
    a.add_argument('--folder',type=Path,default=ROOT/'results')
    a.add_argument('--load',type=Path)
    a.add_argument('--save',type=Path)
    a.add_argument('--events',default='')
    a.add_argument('--ask',nargs='*',default=[])
    a.add_argument('--cut',action='store_true',help='仅在投奔句阻断第二地址读取')
    opt=a.parse_args()
    p,ema=network(opt.model,opt.seed,opt.folder)
    if opt.load:
        raw=opt.load.read_bytes()
        if len(raw)!=4096: sys.exit('存档需要恰好 4096 字节。')
        M=np.frombuffer(raw,dtype='<f4').copy().reshape(1,32,32)
        if not np.isfinite(M).all(): sys.exit('无效的存档。')
    else: M=state.blank(p,1)
    for sent in opt.events.strip().rstrip('。').split('。'):
        if not sent: continue
        if len(sent)!=6: sys.exit('每条陈述需要六个汉字。')
        try: u,w,v=[WORDS2.index(sent[i:i+2]) for i in (0,2,4)]
        except ValueError: sys.exit('有词不在词表里。')
        if not ((u<24 and w in (48,50,51) and 24<=v<48) or (24<=u<48 and w==49 and v<24) or
                (u<24 and w==54 and v<24 and opt.model=='indirect')):
            sys.exit('句式不在实验范围内。')
        event=np.array([[u,w,v]])
        M=(step2(p,M,event,not(opt.cut and w==JOIN)) if opt.model=='indirect' else state.step(p,M,event))
        print('已读',sent)
    if opt.save:
        with opt.save.open('xb') as f: f.write(M.astype('<f4').tobytes())
        print('已保存',M.nbytes,'字节')
    for name in opt.ask:
        if name not in WORDS2[:24]: sys.exit('人名不在词表中。')
        print(name,'→',WORDS2[state.predict(p,ema,M,query(np.array([WORDS2.index(name)])))[0]])
if __name__=='__main__':
    main()
