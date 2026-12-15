"""Chinese ledgers maintain full-precision machine-readable sources in the study directories."""
from scorelib import *
import csv
names=dict(feedback='反馈选样',random='分层随机',matched='题型配平随机',cold='冷启动')
domains=dict(all='完整测试集',arith='仅数字算式',letter='仅含字母',backlog='按候选比例4比1',style0='普通页',style1='方格页')
A=D/'evidence';A.mkdir(exist_ok=True)
def source(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(fn,title,records):
    with (A/fn).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(title)
        for r in records:
            assert len(r)==len(title),(len(r),len(title))
            w.writerow([round(x,5) if isinstance(x,float) else x for x in r])
def main():
    ledger=[];paired=[];versions=[];diff=[];selected=[];case=[]
    for tag,title in [('repeat','混合版式'),('shift','新题型回流')]:
        d=D/tag;m=read(d/'summary.json')
        for r in m['cold']+m['ledger']:
            n=r['round']
            ledger.append([title,'验证' if r['split']=='val' else '锁定测试',names[r['arm']],n,r.get('n',1),30+(30 if tag=='repeat' else 6)*n,240+(240 if tag=='repeat' else 48)*n,
                  *[100*r[k] for k in ['map50','ocr','f1']],*[r.get(k,'') for k in ['delta_ap','delta_ocr','delta','p50','p95','mib','tp','wrong','miss','extra','corrected','regressed']]])
        for q in m['pairs']:
            paired.append([title,domains[q['scope']],q['round'],names[q['left']],names[q['right']],
              *[q[k] for k in ('n','left_f1','right_f1','gap','low','high','wins','ties','min','max','sd','p_signflip')],'通过' if q['stable'] else '未通过'])
        for r in source(d/'choices.csv'):
            versions.append([title,names[r['arm']],*[r[k] for k in ('seed','round','pages','exercises','yolo_epochs','steps','data_id','selection','parent','model_id','yolo','paddle','cfg')]])
        for r in source(d/'differences.csv'):
            diff.append([title,domains[r['scope']],r['round'],r['seed'],names[r['left']],names[r['right']],float(r['left_f1']),float(r['right_f1']),float(r['gap'])])
        for r in m['acquired']:
            selected.append([title,names[r['arm']],r['round'],r['n'],r['new_pages'],r['letters'] if tag=='shift' else '',r['new_unique'],r['miss'],r['extra'],r['wrong'],sum(r[k] for k in ['miss','extra','wrong'])])
    save('整页进化账本.csv',['任务','分区','策略','轮次','模型数','累计页数','累计框与转写数','mAP50%','匹配框文字准确率%','端到端F1%','mAP增量_百分点','文字增量_百分点','F1增量_百分点','单页P50均值_ms','单页P95均值_ms','体积_MiB','定位转写全对','错读','漏检','误检','本轮修复','本轮退化'],ledger)
    save('配对检验.csv',['任务','分区','轮次','左侧','右侧','配对数','左侧F1%','右侧F1%','差值_百分点','配对95%下限','配对95%上限','胜','平','最小差值','最大差值','种子差值标准差','种子符号翻转双侧p','预设稳定条件'],paired)
    save('逐种子差值.csv',['任务','分区','轮次','种子','左侧','右侧','左侧F1%','右侧F1%','配对差值_百分点'],diff)
    save('整页版本链.csv',['任务','策略','种子','轮次','累计训练页','累计标注题','检测训练遍数','识别更新步数','有序图像清单摘要','选样记录摘要','父模型摘要','模型摘要','YOLO权重摘要','OCR权重摘要','OCR配置摘要'],versions)
    save('新增页错误构成.csv',['任务','策略','轮次','种子数','新页数','含字母页数均值','新增不同转写数均值','漏检均值','误检均值','错读均值','合计均值'],selected)
    for i in range(1,4):
        e=read(D/f'ls_replay/r{i}-feedback/receipt.json')
        for r in e['new_events']:
            case.append([i,e['project'],r['task'],r['id'],e['model'],r['stats']['pred'],r['stats']['miss'],r['stats']['extra'],r['stats']['wrong'],r['sha256'],r['prediction_id'],r['feedback_id'],e['dataset'],e['handoff']])
    assert len(case)==len(set(x[3] for x in case))==18
    save('审校回放.csv',['轮次','项目','任务','页面','预测版本','预测框','漏检','误检','错读','原图摘要','预测编号','反馈编号','导出快照','回放训练清单摘要'],case)
    print('verified version rows',len(versions),'cases',len(case))
if __name__=='__main__':main()
