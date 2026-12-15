"""Review the frozen adaptive quota candidate against the previous classroom release. No test data."""
from pathlib import Path
import sys,os,requests
D=Path(__file__).resolve().parent;V=D.parent
sys.path[:0]=[str(V/'.api_deps'),str(V)]
from loop.service import gate
from loop.common import sha,read,write
from smoke import get,post
def main():
    choice=read(V/'confirm/quota_gate.json');accept=choice['selected'];name='r3-quota'
    graph=read(D/'assets/r3-quota/export.json')
    assert graph['seed']==accept['seed'] and graph['gate']==sha(V/'confirm/quota_gate.json')
    assert get('health')['model_version']=='r3-feedback'
    active=read(D/'state/models/r3-feedback.json')
    news=read(D/'state/models/r3-quota.json')
    try:gate(news['validation'],active['validation']);status=200
    except ValueError:status=409
    assert not (V/'proof/quota_http.json').exists()
    calls=[]
    def switch(version,expected=200):
        data=post('deploy',dict(model_version=version),expected) if version else post('rollback',{},expected)
        state=get('health')
        calls.append(dict(action=version or 'rollback',code=expected,response=data,state=state['model_version']))
        print(calls[-1],flush=True)
        return state['model_version']
    new=switch(name,status)
    probe=None
    if status==200:
        assert new==name
        val=read(V/'sheet/train.json')
        case=next(p for p in val['pool1'] if p['id'] not in graph['selected'])
        src=V/'sheet/images'/(case['id']+'.jpg')
        assert sha(src)==case['sha256']
        key=post('images',src.read_bytes())['image_id']
        probe=post('predict',dict(image_id=key))
        assert probe['model_version']==name and len(probe['regions'])>0
        assert switch(None)=='r3-feedback'
        assert switch(name)==name
    else:assert new=='r3-feedback'
    write(V/'proof/quota_http.json',dict(active=new,events=calls,prediction=probe,selected=accept['seed'],cpu=news['validation'],previous=active['validation']),immutable=True)
if __name__=='__main__':main()
