from pathlib import Path
import sys
A=Path(__file__).resolve().parent
sys.path.insert(0,str(A))
import cpu
from overlap import keep
class Live(cpu.Static):
    def __init__(self,m):
        super().__init__(m)
        if m.get('nms_iou') is None:return
        if m['overlap_sha']!=cpu.sha(A/'overlap.py') or m['nms_iou']!=.8:
            raise ValueError('Postprocessing mismatch')
        predict=self.det.predict
        def filtered(*args,**kwargs):
            result=predict(*args,**kwargs)[0]
            candidates=[dict(box=[round(float(x)) for x in b],score=float(s),index=i) for i,(b,s) in enumerate(zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy())) if b[2]-b[0]>=4 and b[3]-b[1]>=4]
            return [result[[v['index'] for v in keep(candidates)]]]
        self.det.predict=filtered
cpu.Static=Live
if __name__=='__main__':cpu.serve()
