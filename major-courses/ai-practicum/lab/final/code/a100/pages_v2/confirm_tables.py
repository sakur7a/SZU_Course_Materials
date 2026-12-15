from public_tables import *
def details():
    root=D/'confirm';s=read(root/'summary.json')
    names.update(quota='自主反馈配额',prior='固定题型配额',random='同池随机')
    panels=dict(fresh='独立48页',old='复用160页')
    records=[]
    for r in s['pairs']:
        records.append([panels[r['panel']],domains[r['scope']],r['round'],names[r['left']],names[r['right']],r['n'],
                r['left_f1'],r['right_f1'],r['gap'],r['low'],r['high'],r['wins'],r['ties'],r['sd'],r['p_signflip'],'满足' if r['stable'] else '未满足'])
    save('独立确认_配对区间.csv',['测试组','构成','轮次','左侧','右侧','配对数','左F1%','右F1%','差值_百分点','配对95%下限','配对95%上限','胜','平','差值标准差','种子符号翻转双侧p','稳定条件'],records)
    data=[]
    for q in s['cold']+s['ledger']:
        data.append([panels[q['panel']],names[q['arm']],q['round'],q.get('n',1),30+6*q['round'],240+48*q['round'],
                     *[q[k]*100 for k in ('map50','ocr','f1')],*[q.get(k,'') for k in ('delta_ap','delta_ocr','delta','mib','p50','p95','tp','wrong','miss','extra','corrected','regressed')]])
    save('独立确认_进化账本.csv',['测试组','策略','轮次','模型数','累计页数','累计题数','mAP50%','文字准确率%','端到端F1%','mAP增量_百分点','文字增量_百分点','F1增量_百分点','体积_MiB','P50_ms','P95_ms','定位转写全对','错读','漏检','误检','修复','退化'],data)
    save('独立确认_逐种子差值.csv',['测试组','分区','轮次','种子','左侧','右侧','左F1%','右F1%','差值_百分点'],[[panels[q['panel']],domains[q['scope']],q['round'],q['seed'],names[q['left']],names[q['right']],float(q['left_f1']),float(q['right_f1']),float(q['gap'])] for q in source(root/'differences.csv')])
    save('独立确认_版本链.csv',['策略','种子','轮次','累计页数','累计题数','新增字母页','检测训练遍数','识别更新步数','有序图像清单摘要','选样记录摘要','父模型摘要','模型摘要','YOLO权重摘要','OCR权重摘要','OCR配置摘要'],[[names[r['arm']],*[r[k] for k in ('seed','round','pages','exercises','letters','yolo_epochs','steps','data_id','selection','parent','model_id','yolo','paddle','cfg')]] for r in source(root/'choices.csv')])
if __name__=='__main__':details()
