from engine import *
import re
e=Engine()
e.predict(image(ROOT/'desk/state/numbers.png'),'base')
emit(ready=True,gpu=paddle.device.cuda.get_device_name(0) if e.gpu else 'CPU')
for line in sys.stdin:
 try:
  q=json.loads(line)
  if q['cmd']=='predict' and q['version']=='base':
   mat=cv2.imdecode(np.frombuffer(base64.b64decode(q['image']),dtype=np.uint8),cv2.IMREAD_COLOR)
   result=e.predict(mat,q['version'])
   emit(result=dict(ms=result['ms'],regions=[dict(xyxy=q['box'],score=q['score'],ocr_score=q['confidence'],text=q['prediction'],raw_text=q['prediction']) for q in result['predictions']]))
  else:raise ValueError('unknown action')
 except Exception as exc:
  traceback.print_exc();emit(error=str(exc)[:180])
