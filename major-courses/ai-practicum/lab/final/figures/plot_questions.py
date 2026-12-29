"""Supplementary results. Requires Matplotlib, SciencePlots and Source Han Serif CN."""
import csv
from plot_project import setup, PROJECT, INK, BLUE, TEAL, AMBER, GRID, MUTED, plt, finish


def table(name):
    with (PROJECT / 'results' / name).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def panel(name, title, data, labels, ticks, limits):
    n = len(labels)
    fig = plt.figure(figsize=(13, 2 + .75*n), dpi=180)
    height = fig.get_figheight()
    ax = fig.add_axes([.34, .6/height, .37, .75*n/height])
    fig.text(.5, 1-.48/height, title, ha='center', color=INK, weight='bold', fontsize=21)
    for x, label in [(.176, '对比组（前者减后者）'), (.525, '整页 F1 差值（百分点）'), (.854, '差值与配对 95% 区间')]:
        fig.text(x, 1-1.12/height, label, color=MUTED, ha='center', fontsize=15.5)
    ax.set(xlim=limits, ylim=(-.5,n-.5), xticks=ticks, yticks=[])
    ax.spines['left'].set_visible(False)
    ax.tick_params(length=0, labelsize=15)
    ax.grid(axis='x',color=GRID)
    ax.axvline(0,color=MUTED,lw=1.6,ls='--')
    def signed(x):
        return f'{x:+.2f}'.replace('-', '−')
    for i,(key,label,color) in enumerate(labels):
        y=n-1-i
        mid,lo,hi=data[key]
        assert limits[0]<lo<=mid<=hi<limits[1]
        ax.errorbar(mid,y,xerr=[[mid-lo],[hi-mid]],fmt='o',color=color,lw=3,ms=10,capsize=6,capthick=2)
        for x,txt,align,c in [(-.065,label,'right',INK),(1.195,signed(mid),'right',color),
                              (1.22,f'[{signed(lo)}, {signed(hi)}]','left',INK)]:
            ax.text(x,y,txt,ha=align,va='center',transform=ax.get_yaxis_transform(),color=c,
                    fontsize=16.5 if x<1.2 else 15,weight='bold' if c==color else 'normal')
    finish(fig,name+'.png')


if __name__=='__main__':
    setup()
    controls={(r['左组'],r['右组']):tuple(float(r[k]) for k in ['差值（百分点）','逐项95%下限','逐项95%上限'])
              for r in table('同种子同预算比较.csv') if r['轮次']=='3' and r['测试口径']=='均衡'}
    panel('feedback-check','更换随机基线与减少反馈后的第三轮表现',controls,[
        (('反馈配额','原随机'),'完整反馈 − 首次随机',BLUE),
        (('反馈配额','第二次随机'),'完整反馈 − 第二次随机',BLUE),
        (('反馈配额','两次随机均值'),'完整反馈 − 两次随机均值',TEAL),
        (('稀疏反馈','第二次随机'),'25% 反馈 − 第二次随机',AMBER),
        (('稀疏反馈','反馈配额'),'25% 反馈 − 完整反馈',AMBER)],
        [-4,-2,0,2,4,6,8],(-4.6,9))
    explore={(r['左侧'],r['右侧']):tuple(float(r[k]) for k in ['差值_百分点','配对95%下限','配对95%上限'])
             for r in table('配对检验.csv') if r['任务']=='新题型回流' and r['轮次']=='3' and r['分区']=='完整测试集'}
    panel('coverage-check','固定题型名额后，直接挑难页的收益',explore,[
        (('反馈选样','分层随机'),'高错页优先 − 分层随机',BLUE),
        (('题型配平随机','分层随机'),'同配额随机 − 分层随机',TEAL),
        (('反馈选样','题型配平随机'),'高错页优先 − 同配额随机',AMBER)],
        [-4,-2,0,2,4],(-4.4,5.5))
