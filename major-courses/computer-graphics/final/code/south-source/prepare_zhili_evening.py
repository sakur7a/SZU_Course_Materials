"""为全校模型生成致理楼至致远门的夜景细部。只使用本项目的坐标和本地数据。"""
from pathlib import Path
import argparse
import json
from zhili_geometry import ASSETS, District
import zhili_courtyard
import zhiyuan_canopy
import zhili_gardens


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ASSETS/'modeling/zhili-evening')
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    site=District()
    for part in (zhiyuan_canopy, zhili_courtyard, zhili_gardens):
        part.build(site)
    layers=site.write(args.output)
    if args.report:
        report=dict(site.metrics)
        report['layers']=layers
        report['lights']=sum(row[0]=='L' for row in site.sites)
        report['trees']=sum(row[0]=='T' for row in site.sites)
        report['fixtures']=sum(row[0]=='B' for row in site.sites)
        report['source']='User supplied 3 campus photographs. Dimensions are approximate.'
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
