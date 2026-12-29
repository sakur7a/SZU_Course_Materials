"""Build compact human-readable tables after all checks pass."""
from audit_stats import *
from itertools import product
def load(f):
 with (S/f).open(encoding='utf-8-sig') as src:return list(csv.DictReader(src))
def save(filename,head,rows):
 target=A/'readable';target.mkdir(exist_ok=True)
 with (target/(filename+'.csv')).open('w',encoding='utf-8-sig',newline='') as out:
  writer=csv.writer(out);writer.writerow(head)
  for x in rows:assert len(x)==len(head);writer.writerow(x)
def fmt(x):return round(float(x),5)
names=dict(quota='反馈配额',random='原随机',prior='固定均分',lottery='第二次随机',proportion='按比例配额',sparse='稀疏反馈',mean_random='两次随机均值',feedback='高错页优先',matched='事后配额')
scopes=dict(all='均衡',backlog='4比1',letter='含字母页',arith='数字页',style0='普通版式',style1='方格版式')
modes={'fixed0.4':'统一阈值0.40','fixed0.5':'统一阈值0.50','native':'原验证集校准','dedup':'复用转写去重'}
def support():
 results=load('paired_review.csv')
 def emit(rows):
  return [[p['round'],names[p['left']],names[p['right']],scopes[p['scope']],modes[p['mode']],*[fmt(p[k]) for k in ('left_f1','right_f1','delta','low','high')],p['wins'],p['pairs'],p['comparison_family'],fmt(p['corrected_lower']),fmt(p['corrected_upper'])] for p in rows]
 head=['轮次','左组','右组','测试口径','检测处理','左F1%','右F1%','差值（百分点）','逐项95%下限','逐项95%上限','胜出','配对数','同轮同口径比较数','组内Bonferroni下限','组内Bonferroni上限']
 save('01_同种子同预算比较',head,emit([p for p in results if p['tag']=='paired' and p['mode']=='native' and p['scope']=='all']))
 save('02_阈值与构成敏感性',head,emit([p for p in results if p['tag']=='paired' and (p['mode']!='native' or p['scope']!='all')]))
 save('03_原12组末轮交叉检验',head,emit([p for p in results if p['tag']=='other12']))
 save('04_组件交叉', ['检测输出来源','识别器来源','测试口径','整页F1%'],list(dict.fromkeys((names[q['detector']],names[q['ocr']],scopes[q['scope']],fmt(q['f1'])) for q in load('component_matrix.csv'))))
 c=dict(total='总差值',detector='检测端（两种更换顺序均值）',ocr='识别器（两种更换顺序均值）',interaction='交互项',detector_only='仅换检测器',ocr_only='仅换识别器')
 save('05_组件边际贡献',['左组','右组','测试口径','分解项','百分点','逐项95%下限','逐项95%上限','正差种子数','种子总数'],[[names[p['left']],names[p['right']],scopes[p['scope']],c[p['component']],*[fmt(p[k]) for k in ('mean','low','high')],p['wins'],p['n']] for p in load('component_effects.csv')])
 save('06_各组实际预算',['阶段','策略','新增页','新增题','新增含字母页均值','新增标签字符均值','入选页错误均值','候选页全部错误均值','稀疏策略保留事件均值'],[[n.split('-')[0],names[n.split('-')[1]],18,144,*[fmt(m[k]) for k in ('letters','chars','corrections','pool_errors')],fmt(m['sparse_observed']) if n=='new-sparse' else ''] for n,m in read(S/'budget.json').items()])
 deployment={'parent':'发布前','parent-nms':'仅去重','ocr-only':'去重并更新识别器'}
 save('07_发布后48页效果',['版本','定位且读对','错读','漏检','误检','预测框','参考题','mAP50%','文字%','整页F1%','P95毫秒'],[[deployment[p['arm']],*[p[k] for k in ['tp','wrong','miss','extra','pred','gt']],*[fmt(float(p[k])*100) for k in ('map50','ocr','f1')],fmt(p['p95'])] for p in load('release_metrics.csv')])
 save('08_发布后分项增益',['左侧','右侧','测试口径','百分点','逐项95%下限','逐项95%上限','同口径三项校正下限','同口径三项校正上限'],[[deployment[p['left']],deployment[p['right']],scopes[p['scope']],*[fmt(p[k]) for k in ('delta','low','high','corrected_lower','corrected_upper')]] for p in load('release_intervals.csv')])
 save('09_逐轮纠错与整页全对',['阶段','组别','轮次','种子数','页数','题数','定位且读对','错读','漏检','误检','整页无错页数','本轮修复题','本轮新增错题','按页平均F1%'],[[p['task'],names[p['arm']],p['round'],p['seeds'],p['pages'],p['questions'],*[fmt(p[k]) for k in ('tp','wrong','miss','extra','exact','corrected','regressed','page_average')]] for p in load('transitions.csv')])
 save('10_测试构成改变',['测试含字母页权重%','左组','右组','左F1%','右F1%','差值（百分点）','逐点95%下限','逐点95%上限','正差种子'],[[p['letter_pct'],names[p['left']],names[p['right']],*[fmt(p[k]) for k in ('meanA','meanB','diff','low','high')],p['wins']] for p in load('prevalence.csv')])
 ledger=[]
 for z in SEEDS:
  for arm in ARMS:
   root=C/'runs'/str(z)/arm;models=read(root/(arm+'_lock.json'))
   for n in (1,2,3):
    k=f'r{n}-{arm}';p=C/'pred'/str(z)/k;model=models[k]
    o=read(p/'test.json');metrics_,_,_=metrics(v,o,model['det']['threshold'])
    ledger.append([z,n,names[arm],30+6*n,240+48*n,*[fmt(metrics_[f]*100) for f in ['map50','ocr','f1']],fmt(metrics_['p95']),model['det']['threshold'],model['det']['sha256'],model['ocr']['sha256'],sha(root/(k+'_selection.json')),sha(p/'test.json')])
 save('11_补充训练的144个版本',['种子','轮次','策略','累计页','累计题','mAP50%','转写准确率%','F1%','P95毫秒','检测阈值','检测权重SHA256','识别权重SHA256','选样清单SHA256','预测SHA256'],ledger)
 assert len(ledger)==144
 print('Supplementary version and review tables complete')
if __name__=='__main__':support()
