"""Reproduce manuscript figures. Matplotlib 3.9.2, SciencePlots 2.2.2. No global settings."""
import scienceplots
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle,FancyArrowPatch,FancyBboxPatch
from PIL import Image
from scorelib import *
import hashlib
F=D.parents[1]/'report_work/pages20261215/figures';F.mkdir(exist_ok=True,parents=True)
fontroot=Path(os.environ.get('SOURCE_HAN_SERIF_DIR',str(Path.home()/'Desktop/resume1/fonts')))
if (D/'fonts').is_dir():fontroot=D/'fonts'
regular=fontroot/'SourceHanSerifCN-Regular.otf';bold=fontroot/'SourceHanSerifCN-Bold.otf'
for path in [regular,bold]:fm.fontManager.addfont(str(path))
plt.style.use(['science','no-latex','bright'])
family=fm.FontProperties(fname=regular).get_name()
navy='#1B3045';blue='#234F91';green='#047467';red='#B74429';ochre='#91570A';grey='#546579';light='#DDE4E8'
plt.rcParams.update({'font.family':family,'font.size':12.,'axes.labelsize':11.7,'xtick.labelsize':10.6,'ytick.labelsize':10.6,
 'axes.unicode_minus':False,'text.usetex':False,'axes.titlesize':12.4,'axes.titlepad':9,'legend.fontsize':10.5,'axes.titleweight':'bold',
 'axes.facecolor':'white','figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':grey,
 'xtick.top':False,'ytick.right':False,'xtick.direction':'out','ytick.direction':'out','xtick.minor.visible':False,'ytick.minor.visible':False,
 'xtick.major.pad':4,'ytick.major.pad':4,'axes.linewidth':.72,'lines.linewidth':1.9,'savefig.pad_inches':.06,'savefig.dpi':360,'text.color':navy})
def bf(n):return fm.FontProperties(fname=bold,size=n)
def grid(a,x=False):
    a.grid(axis='x' if x else 'y',color=light,lw=.65);a.set_axisbelow(True);a.tick_params(length=3)
def save(fig,name):
    fig.savefig(F/(name+'.png'),bbox_inches='tight');plt.close(fig)
def system():
    fig,a=plt.subplots(figsize=(7.5,3.68));fig.subplots_adjust(0,0,1,1);a.set(xlim=(0,750),ylim=(0,368));a.axis('off')
    def link(p,q,c=grey,dash=False):
        a.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=12,shrinkA=0,shrinkB=0,color=c,linewidth=1.25,linestyle=(0,(3,2)) if dash else '-'))
    def box(x,y,caption,r1,r2,col,bg):
        a.add_patch(FancyBboxPatch((x,y),218,89,boxstyle='round,pad=0.0,rounding_size=4',linewidth=1,edgecolor=col,facecolor=bg))
        for label,dy in [(caption,69),(r1,42),(r2,18)]:a.text(x+109,y+dy,label,va='center',ha='center',color=col if dy==69 else navy,fontproperties=bf(12.5) if dy==69 else fm.FontProperties(fname=regular,size=10.85))
    b='#F0F6FB';g='#EDF7F4';o='#FEF7E9'
    box(5,235,'整页识别服务','作业页 → 区域框与转写','/images   /predict',blue,b)
    box(266,235,'反馈与任务队列','对错、类型、可选改正文本','预测快照 → 去重与优先级',blue,b)
    box(527,235,'Label Studio（外部）','公开 API 导入与导出','预测后端 → 逐框审校',ochre,o)
    box(527,98,'数据集版本','原图摘要、标签与父版本','检测标签与识别裁剪',green,g)
    box(266,98,'双模型增量训练','YOLO26n + PP-OCRv5','数据、代码、配置 → 权重',green,g)
    box(5,98,'准入与版本切换','验证指标和时延 → 活动版','/deploy   /rollback',blue,b)
    a.text(114,353,'30 页冷启动 / R0',color=blue,ha='center',va='center',fontproperties=bf(11.6))
    link((114,341),(114,324),blue);link((223,279),(266,279));link((484,279),(527,279));link((636,235),(636,187),ochre)
    link((527,142),(484,142),green);link((266,142),(223,142),green);link((114,187),(114,235),blue)
    a.text(124,210,'更新或回滚',va='center',fontsize=10.6,color=blue);a.text(625,210,'已审校样本',va='center',ha='right',fontsize=10.6,color=ochre)
    link((375,98),(375,47),grey,True);a.text(386,72,'冻结后单向评分',fontsize=10.6,va='center',color=grey)
    a.add_patch(Rectangle((5,3),740,44,fc='#F6F7F9',ec=grey,lw=.8))
    a.text(375,25,'锁定测试页  +  冻结模型    →    检测、转写、端到端 F1 与时延账本    ｜    不参与训练和准入',ha='center',va='center',fontsize=11.1)
    save(fig,'loop')
def case():
    pages=read(D/'manifest.json');page=pages['pool1'][5];image=D/'sheet/images'/f"{page['id']}.jpg"
    q=read(D/'replay_input/r1-feedback_pool.json')[5]
    r=read(D/'ls_replay/r1-feedback/training.json')[0]
    assert page['sha256']==sha(image)==r['sha256'] and r['id']==q['id']==page['id']
    idx=1;gt=page['blocks'];target=gt[idx]
    fig,(a,b)=plt.subplots(1,2,figsize=(7.38,3.54),gridspec_kw={'width_ratios':[1.08,1],'wspace':.095})
    fig.subplots_adjust(0,.085,1,.92);pic=np.asarray(Image.open(image))
    a.imshow(pic);a.axis('off');b.axis('off');b.set(xlim=(0,1),ylim=(0,1))
    a.set_title('（a）首轮候选页的 R0 输出');b.set_title('（b）第 2 题的预测与审校')
    seen=set();stats,_=tally(page,q)
    for p,j in align(gt,q['predictions']):
        x,y,x2,y2=p['box']
        if j is None:color=ochre;line='--'
        else:
            seen.add(j);color=green if norm(p['prediction'])==gt[j]['label'] else red;line='-'
        a.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,lw=1.3,ls=line,ec=color))
        if j==idx:found=p
    for j,ref in enumerate(gt):
        if j not in seen:
            x,y,x2,y2=ref['box'];a.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,lw=1.5,ls=':',ec=blue))
    x,y,x2,y2=target['box']
    loc=b.inset_axes([.035,.654,.93,.322]);loc.imshow(pic);loc.set_xlim(x-14,x2+14);loc.set_ylim(y2+9,y-9);loc.axis('off')
    for i,(lab,v,col) in enumerate([('模型转写',found['prediction'],red),('公开参考',r['blocks'][idx]['label'],green)]):
        ypos=.57-i*.154
        b.text(.045,ypos,lab,fontsize=10.7,color=grey,va='center')
        b.text(.95,ypos,v,fontproperties=bf(14),color=col,va='center',ha='right')
    b.plot([.04,.96],[.32,.32],lw=.8,color=light)
    b.text(.045,.226,f"识别置信度 {found['confidence']*100:.2f}%",fontsize=11.4,va='center')
    b.text(.045,.083,f"任务 {r['task']}   ·   导出 {len(r['blocks'])} 个框和 {len(r['blocks'])} 条转写",fontsize=11.4,va='center')
    a.legend(handles=[Line2D([0],[0],ls=ls,color=c,label=f'{txt} {stats[k]}') for k,c,ls,txt in [('tp',green,'-','正确'),('wrong',red,'-','错读'),('miss',blue,':','漏检'),('extra',ochre,'--','误检')]],loc='upper center',bbox_to_anchor=(.52,.01),frameon=False,ncol=4,columnspacing=.65,handletextpad=.25,handlelength=1,fontsize=9.4)
    save(fig,'example')
def samples():
    fig,axes=plt.subplots(1,2,figsize=(7.5,3.67),gridspec_kw={'wspace':.06});fig.subplots_adjust(0,0,1,.935)
    for a,j,lab in zip(axes,(2,1),['（a）普通版式 · 数字算式','（b）方格版式 · 含字母表达式']):
        p=read(D/'manifest.json')['pool1'][j];f=D/'sheet/images'/f"{p['id']}.jpg";assert sha(f)==p['sha256']
        a.imshow(np.asarray(Image.open(f)));a.axis('off');a.set_title(lab)
    save(fig,'samples')
if __name__=='__main__':system();case();samples()

def group(s,tag='all',left='feedback',right='random'):
    return [row for row in s['pairs'] if row['scope']==tag and row['left']==left and row['right']==right]
def entry(s,n,arm):
    return next(q for q in s['ledger'] if q['round']==n and q['arm']==arm and q['split']=='test') if n else next(q for q in s['cold'] if q['split']=='test')
def paired(s):
    new=s['task']=='shift'
    series=[('random','同池随机',blue,'o','--'),('feedback','反馈选样',green,'s','-')]
    if new:series.append(('matched','题型配平',ochre,'^',':'))
    fig,(a,b)=plt.subplots(1,2,figsize=(7.46,3.19),gridspec_kw={'wspace':.35,'width_ratios':[1.08,1]})
    grid(a);grid(b,True)
    lines=[]
    for arm,label,c,sym,ls in series:
        y=[entry(s,n,arm)['f1']*100 for n in range(4)]
        lines.extend(y)
        a.plot(range(4),y,color=c,lw=1.7,ls=ls,marker=sym,mfc='white',mew=1.35,ms=5.1,label=label)
    width=max(lines)-min(lines);width=max(width,4.)
    a.set(xticks=range(4),xticklabels=['R0','R1','R2','R3'],xlim=(-.13,3.12),ylim=(min(lines)-.13*width,max(lines)+.22*width),ylabel='整页端到端 F1（%）',xlabel='数据轮次',title='（a）相同预算下的迭代')
    a.legend(loc='upper center',ncol=len(series),frameon=False,columnspacing=.65,handlelength=1.2,handletextpad=.21,borderaxespad=.18,fontsize=9.1)
    b.axvline(0,color=grey,ls='--',lw=1)
    limits=[0]
    for row in group(s):
        y=3-row['round'];g=row['gap'];lo=row['low'];hi=row['high'];vals=row['seed_differences'];limits.extend([lo,hi,*vals])
        b.plot([lo,hi],[y,y],lw=2,color=green,marker='|',mew=1.3,ms=8)
        b.scatter([g],[y],s=49,color=green,edgecolors='white',lw=.55,zorder=4)
        b.scatter(vals,y-.22+np.linspace(-.06,.06,len(vals)),color=blue,alpha=.69,s=12,edgecolors='none')
        b.text(g,y+.105,f'{g:+.2f}',color=navy,ha='center',va='bottom',fontsize=10,bbox=dict(fc='white',ec='none',pad=.1))
    span=max(limits)-min(limits)
    b.set(yticks=[2,1,0],yticklabels=['R1','R2','R3'],xlim=(min(limits)-span*.14,max(limits)+span*.14),ylim=(-.58,2.55),xlabel='反馈减随机（百分点）',title='（b）配对差值与 95% 区间')
    save(fig,'shift' if new else 'repeat')
def mechanism(s):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.48,3.22),gridspec_kw={'width_ratios':[.94,1.08],'wspace':.44})
    grid(a);grid(b,True)
    for name,lab,col,off in [('random','随机',blue,-.18),('feedback','反馈',green,.18)]:
        vals=[next(q['letters'] for q in s['acquired'] if int(q['round'])==n and q['arm']==name) for n in (1,2,3)]
        a.bar(np.arange(3)+off,vals,.332,label=lab,color=col)
        for j,v in enumerate(vals):a.text(j+off,v+.09,f'{v:.2f}',color=col,ha='center',fontsize=10)
    a.set(yticks=np.arange(7),ylim=(0,7.3),xticks=range(3),xticklabels=['R1','R2','R3'],ylabel='每轮新增含字母页数（页）',title='（a）每轮新增 6 页的构成')
    a.legend(loc='upper center',ncol=2,frameon=False)
    b.axvline(0,c=grey,ls='--',lw=1);bounds=[0]
    tags=['all','backlog','arith','letter']
    for i,k in enumerate(tags):
        p=group(s,k)[2];y=3-i;c=green if p['gap']>0 else red
        b.plot([p['low'],p['high']],[y,y],color=c,marker='|',ms=9)
        b.scatter(p['gap'],y,s=47,color=c,lw=.7,edgecolors='white',zorder=3)
        b.text(p['gap'],y+.13,f"{p['gap']:+.2f}",ha='center',color=c,fontsize=10,bbox=dict(fc='white',ec='none',pad=.05))
        bounds.extend([p['low'],p['high']])
    pad=(max(bounds)-min(bounds))*.11
    b.set(yticks=range(4),yticklabels=['仅字母页','仅数字页','按 4∶1','各占一半'],ylim=(-.46,3.66),xlim=(min(bounds)-pad,max(bounds)+pad),xlabel='反馈减随机（百分点）',title='（b）R3 随题型比例的变化')
    save(fig,'mechanism')
def mistakes(s1,s2):
    fig,axes=plt.subplots(1,2,figsize=(7.6,2.92),gridspec_kw={'wspace':.3})
    for a,s,title in zip(axes,(s1,s2),['（a）混合版式，480 题','（b）新题型回流，1,280 题']):
        grid(a);tall=0
        for field,label,offset,color in [('miss','漏检',-.255,blue),('extra','误检',0,red),('wrong','错读',.255,green)]:
            y=[entry(s,n,'feedback')[field] for n in range(4)];tall=max(tall,max(y))
            a.bar(np.arange(4)+offset,y,.228,color=color,label=label)
        a.set(ylim=(0,tall*1.3),xticks=np.arange(4),xticklabels=['R0','R1','R2','R3'],title=title)
        a.legend(loc='upper center',ncol=3,columnspacing=.52,handlelength=.9,handletextpad=.36,borderaxespad=.18,frameon=False,fontsize=9.5)
    axes[0].set_ylabel('测试页平均错误总数（个）')
    save(fig,'mistakes')
def result():
    a,b=(read(D/t/'summary.json') for t in ('repeat','shift'))
    paired(a);paired(b);mechanism(b);mistakes(a,b)
if __name__=='__main__' and (D/'shift/summary.json').exists() and (D/'repeat/summary.json').exists():result()

def confirmation(c):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.56,3.19),gridspec_kw={'wspace':.31,'width_ratios':[1.11,1]})
    grid(a);grid(b,True)
    series=[('random','随机',blue,'o','--'),('quota','反馈配额',green,'s','-'),('prior','固定配额',ochre,'^',':')]
    points=[]
    for name,label,color,mark,sty in series:
        arr=[c['cold'][0]['f1']*100]+[100*next(x['f1'] for x in c['ledger'] if x['panel']=='fresh' and x['round']==r and x['arm']==name) for r in (1,2,3)]
        points.extend(arr)
        a.plot(range(4),arr,color=color,lw=1.8,ls=sty,marker=mark,mfc='white',ms=5.5,mew=1.3,label=label)
    span=max(points)-min(points)
    a.set(xticks=range(4),xticklabels=['R0','R1','R2','R3'],xlim=(-.12,3.13),ylim=(min(points)-.1*span,max(points)+.27*span),ylabel='整页端到端 F1（%）',title='（a）未用过的 48 张整页',xlabel='数据轮次')
    a.legend(loc='upper center',frameon=False,ncol=3,columnspacing=.64,handlelength=1.05,handletextpad=.24,borderaxespad=.13,fontsize=9.5)
    b.axvline(0,c=grey,ls='--',lw=1)
    bounds=[0]
    for r in (1,2,3):
        q=next(v for v in c['pairs'] if v['panel']=='fresh' and v['scope']=='all' and v['round']==r and v['left']=='quota' and v['right']=='random')
        y=3-r;vals=q['seed_differences'];bounds.extend([q['low'],q['high'],*vals])
        b.plot([q['low'],q['high']],[y,y],marker='|',ms=9,ls='-',color=green)
        b.scatter(q['gap'],y,color=green,s=43,edgecolors='white',lw=.5,zorder=4)
        b.scatter(vals,y-.225+np.linspace(-.086,.086,len(vals)),color=blue,alpha=.73,s=12,edgecolors='none')
        b.text(q['gap'],y+.11,f"{q['gap']:+.2f}",va='bottom',ha='center',color=navy,fontsize=10,bbox=dict(fc='white',ec='none',pad=.1))
    pad=.10*(max(bounds)-min(bounds))
    b.set(xlim=(min(bounds)-pad,max(bounds)+pad),yticks=[2,1,0],yticklabels=['R1','R2','R3'],ylim=(-.57,2.59),title='（b）16 对种子的差值',xlabel='自主反馈配额减随机（百分点）')
    save(fig,'confirm')
if __name__=='__main__' and (D/'confirm/summary.json').exists():confirmation(read(D/'confirm/summary.json'))

def origin_cost(s):
    fig,(a,b)=plt.subplots(1,2,figsize=(7.5,2.80),gridspec_kw={'wspace':.36})
    grid(a);grid(b)
    x=np.arange(4)
    for i,(k,l,col) in enumerate([('miss','漏检',blue),('extra','误检',red),('wrong','错读',green)]):
        z=[entry(s,j,'feedback')[k] for j in x]
        a.bar(x+(i-1)*.253,z,.23,label=l,color=col)
    a.set(xticks=x,xticklabels=['R0','R1','R2','R3'],yticks=[0,25,50,75,100],ylim=(0,123),ylabel='错误数（个）',title='（a）反馈组在 60 页上的错误')
    a.legend(frameon=False,ncol=3,loc='upper center',borderaxespad=.16,handlelength=1,handletextpad=.3,columnspacing=.6,fontsize=9.5)
    for arm,col,mk in [('random',blue,'o'),('feedback',green,'D')]:
        for i in (1,2,3):
            v=entry(s,i,arm);tx=v['p95'];ty=v['f1']*100
            b.scatter(tx,ty,c=col,marker=mk,s=35)
            offset={('random',1):(4,-4),('random',2):(4,-10),('random',3):(5,0),('feedback',1):(-4,-14),('feedback',2):(4,-3),('feedback',3):(-7,5)}
            b.annotate(f'R{i}',(tx,ty),xytext=offset[arm,i],textcoords='offset points',color=col,fontsize=9.7)
    b.set(xlim=(69.6,78.6),ylim=(77.2,86.8),xticks=[70,72,74,76,78],yticks=[78,80,82,84,86],xlabel='单页 P95 均值（ms）',ylabel='端到端 F1（%）',title='（b）A100 上的精度与时延')
    b.legend(handles=[Line2D([0],[0],marker='o',ms=5,color=blue,ls='',label='随机'),Line2D([0],[0],marker='D',ms=5,color=green,ls='',label='反馈')],loc='upper right',ncol=2,frameon=False,borderaxespad=.06,handlelength=.9,handletextpad=.3,columnspacing=.65,fontsize=9.5)
    save(fig,'error_cost')
if __name__=='__main__' and (D/'repeat/summary.json').exists():origin_cost(read(D/'repeat/summary.json'))
