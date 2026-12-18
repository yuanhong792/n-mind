"""Optional export. Requires Matplotlib and a Chinese font, in addition to NumPy."""
from engine import ROOT,readcsv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,findfont
import os
font=FontProperties(fname=os.environ.get('INTENT_FONT') or findfont(FontProperties(family=['Noto Sans CJK SC','Noto Sans CJK JP','Microsoft YaHei','PingFang SC']),fallback_to_default=False))
bg='#FAFBF9';navy='#142D43';grey='#435F71';sea='#057967';blue='#3658A2'
fig=plt.figure(figsize=(12,6.8),dpi=145,facecolor=bg)
def txt(x,y,t,sz=12,c=navy,align='left'):
    fig.text(x,y,t,ha=align,va='center',fontsize=sz,fontproperties=font,color=c)
txt(.051,.937,'N-MIND    /    INTENT-03A      ·      16 × 16 网格      ·      无反馈翻转',11,sea)
txt(.05,.855,'换路后，首趟到达和三趟内到达的比较结果相反',22)
txt(.051,.785,'横轴为成功率之差（百分点） ＝  记住 16 条受阻通道 － 保留最近 16 步',12,grey)
ax=fig.add_axes([.291,.205,.49,.48],facecolor=bg)
ax.set_xlim(-23,16)
ax.set_ylim(-.5,3.5)
ax.set_xticks([-20,-15,-10,-5,0,5,10,15])
ax.tick_params(axis='x',labelsize=10,colors=grey,length=0,pad=9)
ax.set_yticks([])
for spine in ax.spines.values():spine.set_visible(False)
ax.grid(axis='x',color='#DCE3E8',linewidth=.7)
ax.axvline(0,color=grey,lw=1.1)
src=list(readcsv('horizon_pairs.csv'))
for ix,(seq,field,title) in enumerate([('XXX','first','原图  ·  同一趟次'),('XYX','first','换图  ·  首趟完成'),('XYX','any','换图  ·  三趟至少一次'),('XYX','all_three','换图  ·  三趟全部完成')]):
    y=3-ix
    txt(.05,.205+.12*(y+.5),title,12.2)
    if ix:ax.axhline(y+.5,color='#DCE3E8',lw=.8)
    for name,off,color,xout in [('main',.125,blue,.851),('extra',-.125,sea,.951)]:
        sel=next(r for r in src if (r['batch'],r['n'],r['policy'],r['noise'],r['series'],r['pair'],r['metric'])==(name,'16','plan','0',seq,'D16-C',field))
        d,l,h=(float(sel[k]) for k in ('delta_pp','lo_pp','hi_pp'))
        ax.plot([l,h],[y+off]*2,color=color,linewidth=2.5,solid_capstyle='round')
        ax.scatter([d],[y+off],color=color,s=70,marker='o' if name=='main' else 'D',zorder=3,linewidth=.8,edgecolor=bg)
        txt(xout,.205+.12*(y+.5),f'{d:+.1f}',13,color,'right')
txt(.851,.715,'首批',11,blue,'right');txt(.951,.715,'追加批',11,sea,'right')
txt(.291,.715,'←  最近 16 步更高',10,grey);txt(.78,.715,'受阻通道记忆更高  →',10,grey,'right')
txt(.05,.092,'每批 128 对地图，包含 256 个阶段起点。圆点为首批，菱形为追加批，线段为按地图对重抽的 95% 区间。',10.3,grey)
txt(.05,.047,'使用相同的程序规划器。首次抵达与连续抵达分开计分。两批均未更新神经权重。',10.3,grey)
fig.savefig(ROOT/'N-MIND_INTENT-03A.png',facecolor=bg)
