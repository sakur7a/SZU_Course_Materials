"""Reproducible new figures. Python 3.10+, numpy, Matplotlib, SciencePlots and Source Han Serif CN."""
import scienceplots
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import csv,os,sys,json
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent;M=A/'metrics'
font=Path(os.environ.get('SOURCE_HAN_SERIF_DIR',Path.home()/'Desktop/resume1/fonts'))
reg=font/'SourceHanSerifCN-Regular.otf';bold=font/'SourceHanSerifCN-Bold.otf'
for f in (reg,bold):fm.fontManager.addfont(str(f))
plt.style.use(['science','no-latex','bright'])
navy='#19314B';green='#087360';red='#AE401D';blue='#315AA2';gray='#ADB7C2'
plt.rcParams.update({'font.family':fm.FontProperties(fname=reg).get_name(),'font.size':12,'axes.edgecolor':'#566574','text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.right':False,'axes.spines.top':False,'xtick.top':False,'ytick.right':False,'xtick.minor.visible':False,'ytick.minor.visible':False,'xtick.direction':'out','ytick.direction':'out','xtick.major.pad':4,'ytick.major.pad':3,'axes.linewidth':.85,'axes.facecolor':'white','figure.facecolor':'white','savefig.dpi':360,'savefig.pad_inches':.05})
def bf(n):return fm.FontProperties(fname=bold,size=n)
def rows(f):
 with (M/f).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def one(ax):
 dat=[p for p in rows('prevalence.csv') if p['left']=='quota' and p['right']=='random'];assert len(dat)==21
 x,y,l,h=[np.array([float(q[k])for q in dat]) for k in ['letter_pct','diff','low','high']]
 ax.fill_between(x,l,h,alpha=.14,color=green,lw=0)
 ax.plot(x,y,color=green,lw=1.8)
 ax.axhline(0,linewidth=1,linestyle='--',color='#575D66')
 ax.set(xlim=(-3,103),ylim=(-8,21),xticks=[0,20,50,80,100],yticks=[-5,0,5,10,15,20],xlabel='测试中含字母页的权重（%）',ylabel='F1 差值（百分点）')
 ax.set_title('（a）反馈配额减分层随机',fontproperties=bf(12.4),pad=10)
 ax.grid(axis='y',color='#DAE0E4',lw=.65);ax.set_axisbelow(True)
 for j,c,xy in [(4,red,(3,-20)),(10,green,(-25,22))]:
  ax.scatter(x[j],y[j],s=33,color=c,zorder=4)
  ax.annotate(f"{y[j]:+.2f}".replace('-','−'),(x[j],y[j]),xytext=xy,textcoords='offset points',color=c,fontsize=11,ha='center',weight='bold',arrowprops=dict(arrowstyle='-',color=c,lw=.65,shrinkB=4))
def two(ax):
 labels=['随机','反馈','固定'];a=['random','quota','prior'];mat=np.zeros((3,3))
 for q in rows('component_matrix.csv'):
  if q['scope']=='all':mat[a.index(q['detector']),a.index(q['ocr'])]=float(q['f1'])
 assert np.all(mat>0)
 cmap=LinearSegmentedColormap.from_list('tones',['#edf2f9','#c2d6ec','#82b2ac','#356b6b'])
 ax.imshow(mat,cmap=cmap,aspect='auto')
 for i in range(3):
  for j in range(3):
   if i==j:ax.add_patch(Rectangle((j-.488,i-.488),.976,.976,fill=False,lw=1.4,ec=navy))
   ax.text(j,i,f'{mat[i,j]:.2f}',fontproperties=bf(11.4),color='#ffffff' if mat[i,j]>(mat.min()+.78*np.ptp(mat)) else navy,ha='center',va='center')
 ax.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,xlabel='识别器来源',ylabel='检测框来源')
 ax.tick_params(length=0)
 ax.set_title('（b）交叉组合的整页 F1（%）',fontproperties=bf(12.4),pad=10)
 for s in ax.spines.values():s.set_visible(False)
if __name__=='__main__':
 fig,axes=plt.subplots(1,2,figsize=(7.55,2.98),gridspec_kw={'wspace':.44,'width_ratios':[1.14,1]})
 one(axes[0]);two(axes[1])
 fig.savefig(A/'review.png',bbox_inches='tight');plt.close(fig)
