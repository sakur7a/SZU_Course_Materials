"""Label Studio public API adapter and lossless OCR annotation conversion."""
import json
import hashlib
import math
import os
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .common import now, write, digest, sha
from .metrics import normalize

LABEL_CONFIG='''<View><Image name="image" value="$image" zoom="true"/>
<RectangleLabels name="bbox" toName="image"><Label value="expression" background="#36b37e"/></RectangleLabels>
<TextArea name="transcription" toName="image" perRegion="true" editable="true" required="false" maxSubmissions="1" rows="1" displayMode="region-list" placeholder="输入完整算式，如50+40=90"/></View>'''


def prediction_result(regions,width,height):
    result=[]
    for i,region in enumerate(regions):
        rid=f'region-{i}';x1,y1,x2,y2=region['xyxy']
        result.append({'id':rid,'type':'rectanglelabels','from_name':'bbox','to_name':'image',
            'original_width':width,'original_height':height,'image_rotation':0,
            'score':region.get('score',0),'value':{'x':x1/width*100,'y':y1/height*100,
            'width':(x2-x1)/width*100,'height':(y2-y1)/height*100,'rotation':0,'rectanglelabels':['expression']}})
        result.append({'id':rid,'type':'textarea','from_name':'transcription','to_name':'image',
                       'value':{'text':[region.get('text','')]}})
    return result


def parse_annotation(task):
    annotations=[a for a in task.get('annotations',[]) if not a.get('was_cancelled')]
    if not annotations: raise ValueError('Task has no completed annotation')
    # Revisions are chosen explicitly by timestamp; exports retain all earlier annotations.
    annotation=max(annotations,key=lambda a:(a.get('updated_at') or a.get('created_at') or '',a['id']))
    result=annotation['result']; texts={r['id']:'\n'.join(r['value'].get('text',[])) for r in result if r['type']=='textarea'}
    boxes=[]
    for region in result:
        if region['type']!='rectanglelabels': continue
        if region['value']['rectanglelabels']!=['expression']: raise ValueError('Unexpected label')
        w,h=region['original_width'],region['original_height'];v=region['value']
        if region.get('image_rotation',0): raise ValueError('Image-level rotation must be resolved before export')
        x,y=v['x']/100*w,v['y']/100*h;bw,bh=v['width']/100*w,v['height']/100*h
        theta=math.radians(v.get('rotation',0));c,s=math.cos(theta),math.sin(theta)
        pts=[[x+u*c-z*s,y+u*s+z*c] for u,z in [(0,0),(bw,0),(bw,bh),(0,bh)]]
        if bw<=0 or bh<=0: raise ValueError('Invalid rectangle')
        xx,yy=zip(*pts)
        box={'box_id':len(boxes),'polygon':pts,'xyxy':[max(0,min(xx)),max(0,min(yy)),min(w,max(xx)),min(h,max(yy))],
             'text':normalize(texts.get(region['id'],'')),'width':w,'height':h}
        if box['xyxy'][2]<=box['xyxy'][0] or box['xyxy'][3]<=box['xyxy'][1]: raise ValueError('Box outside image')
        boxes.append(box)
    return {'task_id':task['id'],'annotation_id':annotation['id'],'boxes':boxes,
            'external_id':task['data'].get('image_id') or task['data'].get('external_id','').split(':')[0],
            'source':task['data'].get('source','unknown')}


class LabelStudio:
    def __init__(self,url=None,token=None,project=None):
        self.url=(url or os.environ.get('LABEL_STUDIO_URL','http://127.0.0.1:8080')).rstrip('/')
        self.project=project or os.environ.get('LABEL_STUDIO_PROJECT')
        self.session=requests.Session()
        self.session.trust_env=False
        token=token or os.environ.get('LABEL_STUDIO_TOKEN')
        if not token: raise ValueError('Set LABEL_STUDIO_TOKEN')
        self.session.headers['Authorization']=os.environ.get('LABEL_STUDIO_AUTH_SCHEME','Token')+' '+token

    def request(self,method,path,**kwargs):
        response=self.session.request(method,self.url+path,timeout=30,**kwargs)
        response.raise_for_status()
        return response.json() if response.content else None

    def setup(self,backend_url=None):
        if not self.project:
            result=self.request('POST','/api/projects/',json={'title':'口算审校 · Kaggle 课堂演示','label_config':LABEL_CONFIG})
            self.project=result['id']
        else:
            self.request('GET',f'/api/projects/{self.project}/')
        if backend_url:
            self.request('POST','/api/ml/',json={'project':int(self.project),'url':backend_url,'title':'Versioned worksheet preannotations'})
        return {'project':self.project,'url':self.url}

    def tasks(self):
        if not self.project: raise ValueError('Set LABEL_STUDIO_PROJECT')
        page=1
        while True:
            result=self.request('GET','/api/tasks/',params={'project':self.project,'page':page,'page_size':100})
            items=result.get('tasks',result.get('results',[])) if isinstance(result,dict) else result
            yield from items
            if len(items)<100 or (isinstance(result,dict) and result.get('total') is not None and page*100>=result['total']): break
            page+=1

    @staticmethod
    def uploaded_url(upload):
        value=upload['file']
        if value.startswith(('http://','https://')):value=urlsplit(value).path
        if value.startswith('upload/'):value='/data/'+value
        if not value.startswith('/data/upload/'):raise ValueError('Unexpected Label Studio upload URL')
        return value

    def uploaded_bytes(self,url):
        response=self.session.get(self.url+url,timeout=30)
        response.raise_for_status()
        return response.content

    def prepare_image(self,task,image_path):
        """Upload through public API without creating a task; use a browser-relative media URL.

        This avoids cross-port forwarding, mixed-content and CORS dependencies for annotators.
        Existing uploaded bytes are verified and reused, including after a lost upload response.
        """
        path=Path(image_path);identity=task['data'].get('image_id') or task['data']['external_id'].split(':')[0]
        filename=identity+'.png';checksum=sha(path)
        value=self.request('GET',f'/api/projects/{self.project}/file-uploads',params={'all':'true'})
        uploads=value.get('results',[]) if isinstance(value,dict) else value
        upload=None
        for candidate in uploads:
            if candidate['file'].endswith(filename) and candidate.get('size')==path.stat().st_size:
                if hashlib.sha256(self.uploaded_bytes(self.uploaded_url(candidate))).hexdigest()==checksum:
                    upload=candidate;break
        if upload is None:
            with path.open('rb') as image:
                response=self.request('POST',f'/api/projects/{self.project}/import',
                    params={'commit_to_project':'false'},files={'file':(filename,image,'image/png')})
            ids=response['file_upload_ids']
            if len(ids)!=1:raise ValueError('Expected exactly one image upload')
            upload=self.request('GET',f'/api/import/file-upload/{ids[0]}')
            if hashlib.sha256(self.uploaded_bytes(self.uploaded_url(upload))).hexdigest()!=checksum:
                raise ValueError('Platform image differs from the source bytes')
        return {**task,'data':{**task['data'],'image':self.uploaded_url(upload)},'file_upload':upload['id']}

    def import_one(self,task,image_path=None):
        if image_path is not None:task=self.prepare_image(task,image_path)
        # Reconcile after a lost response: external_id survives server-side import.
        matches=[t for t in self.tasks() if t['data'].get('external_id')==task['data']['external_id']]
        if len(matches)>1: raise ValueError('Duplicate remote external_id; manual reconciliation required')
        if matches:
            # Metadata-only refreshes must retain an already migrated same-origin image.
            existing_image=matches[0]['data'].get('image','')
            if image_path is None and existing_image.startswith('/data/upload/'):
                task={**task,'data':{**task['data'],'image':existing_image}}
            if matches[0]['data']!=task['data'] or ('file_upload' in task and matches[0].get('file_upload')!=task['file_upload']):
                # Update feedback metadata, retaining the prediction snapshot and any annotation revisions.
                patch={'data':task['data']}
                if 'file_upload' in task:patch['file_upload']=task['file_upload']
                self.request('PATCH',f"/api/tasks/{matches[0]['id']}/",json=patch)
            return matches[0]['id']
        result=self.request('POST',f'/api/projects/{self.project}/import',params={'return_task_ids':'true'},json=[task])
        ids=result.get('task_ids',[])
        if len(ids)==1: return ids[0]
        matches=[t for t in self.tasks() if t['data'].get('external_id')==task['data']['external_id']]
        if len(matches)!=1: raise ValueError('Cannot reconcile imported task')
        return matches[0]['id']

    def drain(self,store,public_url):
        results=[]
        with store.connect() as db:
            # Serializes this worker across processes; never blindly retries a POST.
            db.execute('BEGIN IMMEDIATE')
            jobs=db.execute("""SELECT q.* FROM queue q WHERE status IN ('pending','failed')
                    ORDER BY q.attempts ASC, (SELECT count(*) FROM feedback f
                    JOIN predictions p ON p.id=f.prediction_id WHERE p.image_id=q.image_id
                    AND json_extract(f.payload,'$.correct')=0) DESC, q.rowid LIMIT 20""").fetchall()
            for job in jobs:
                image=store.image(job['image_id'])
                prediction=db.execute('SELECT * FROM predictions WHERE id=?',(job['prediction_id'],)).fetchone()
                payload=json.loads(prediction['payload'])
                events=[]
                for event in db.execute('SELECT f.*,p.model_version,p.payload prediction_payload FROM feedback f JOIN predictions p ON f.prediction_id=p.id WHERE p.image_id=? ORDER BY f.rowid',(job['image_id'],)):
                    events.append({'feedback_id':event['id'],'prediction_id':event['prediction_id'],'created':event['created'],
                        'model_version':event['model_version'],'feedback':json.loads(event['payload']),
                        'prediction_snapshot':json.loads(event['prediction_payload'])})
                task={'data':{'image':public_url.rstrip('/')+'/images/'+job['image_id'],
                    'external_id':job['image_id']+':'+str(job['generation']),'image_id':job['image_id'],
                    'source':'local_classroom_feedback','prediction_id':prediction['id'],'feedback_events':events},
                    'predictions':[{'model_version':prediction['model_version'],
                         'result':prediction_result(payload['regions'],image['width'],image['height'])}]}
                try:
                    task_id=self.import_one(task,image_path=image['path'])
                    db.execute("UPDATE queue SET status='awaiting_annotation',task_id=?,error=NULL,attempts=attempts+1 WHERE image_id=?",(task_id,job['image_id']))
                    results.append({'image_id':job['image_id'],'task_id':task_id,'status':'awaiting_annotation'})
                except Exception as e:
                    db.execute("UPDATE queue SET status='failed',error=?,attempts=attempts+1 WHERE image_id=?",(str(e),job['image_id']))
                    results.append({'image_id':job['image_id'],'status':'failed','error':str(e)})
        return results

    def export(self,output,store=None,*,active=None):
        tasks=self.request('GET',f'/api/projects/{self.project}/export',params={'exportType':'JSON','download_all_tasks':'true'})
        output=Path(output)
        write(output/'label_studio_raw.json',tasks,immutable=True)
        parsed=[];incomplete=[];superseded=[]
        for task in tasks:
            key=task['data'].get('image_id') or task['data'].get('external_id','').split(':')[0]
            if active is not None and key in active:
                current=active[key]
                if current['task_id']!=task['id'] or current['status'] not in ('awaiting_annotation','completed'):
                    superseded.append(task['id']);continue
                external=task['data'].get('external_id',key)
                if external not in (key,key+':'+str(current['generation'])):
                    raise ValueError('当前标注任务的复核代次不匹配')

            if not any(not a.get('was_cancelled') for a in task.get('annotations',[])):
                incomplete.append(task['id']);continue
            parsed.append(parse_annotation(task))
        write(output/'annotations.json',{'project':self.project,'annotations':parsed,'incomplete_tasks':incomplete,'excluded_previous_tasks':superseded},immutable=True)
        if store:
            with store.connect() as db:
                for task in parsed:
                    db.execute("UPDATE queue SET status='completed',error=NULL WHERE task_id=? AND image_id=?",(task['task_id'],task['external_id']))
        return parsed
