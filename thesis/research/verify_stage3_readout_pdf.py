"""Check the final PDF tables directly against scientific CSV/JSON sources."""
from pathlib import Path
from datetime import datetime,timezone
import csv
import hashlib
import json
import re
from pypdf import PdfReader
import pdfplumber
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'evidence/stage3_20261014';R=BASE/'readout'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=read(R/'pdf_manifest.json');pdf=Path(manifest['pdf']);checks=[]
def check(name,condition,**detail):
    checks.append({'check':name,'passed':bool(condition),**detail})
    if not condition:raise AssertionError(name)
def rows(name):
    with (BASE/'january'/name).open(newline='',encoding='utf-8') as stream:return list(csv.DictReader(stream))
point=rows('point_metrics.csv');interval=rows('interval_metrics.csv');boot=rows('paired_bootstrap.csv')
names={'persistence':'Persistence','seasonal_naive':'Seasonal naive','SARIMA':'SARIMA','ExtraTrees':'Extra Trees','LightGBM':'LightGBM','CatBoost':'CatBoost','Ridge':'Ridge stack'}
models=list(names);hlabel={4:'1 h',12:'3 h',96:'24 h'}
f3=lambda x:f'{float(x):.3f}';sgn=lambda x:f'{float(x):+.4f}';pct=lambda x:f'{float(x)*100:.2f}%'
def select(data,**conditions):
    found=[r for r in data if all(str(r[k])==str(v) for k,v in conditions.items())]
    assert len(found)==1;return found[0]
q=read(BASE/'calibration/quantiles.json')
expected=[]
expected.append([['Horizon','Recipient','Role','Scores','Days','Rank','Radius (MW)']]+[[hlabel[x['horizon_steps']],names[x['model']],x['role'],str(x['n']),str(x['days']),str(x['rank']),f3(x['q_mw'])] for x in q])
expected.append([['Model','1 h','3 h','24 h']]+[[names[m]]+[f3(select(point,horizon_steps=h,model=m,stratum='all_hours')['mae_mw']) for h in (4,12,96)] for m in models])
variants=[(4,'SARIMA','static'),(4,'SARIMA','ACI'),(4,'ExtraTrees','static'),(4,'Ridge','static'),(12,'Ridge','static'),(12,'ExtraTrees','static'),(96,'ExtraTrees','static'),(96,'Ridge','static')]
table=[['Horizon / recipient','Method','PICP all','PICP day','Width all','Width day']]
for h,m,method in variants:
    a=select(interval,horizon_steps=h,model=m,method=method,stratum='all_hours');b=select(interval,horizon_steps=h,model=m,method=method,stratum='daylight')
    table.append([hlabel[h]+' / '+names[m],method,pct(a['picp']),pct(b['picp']),f3(a['mpiw_mw']),f3(b['mpiw_mw'])])
expected.append(table)
table=[['Horizon','Comparator','Difference','95% lower','95% upper']]
for h in (4,12,96):
    for m in models[:-1]:
        r=select(boot,horizon_steps=h,kind='point',candidate='Ridge',comparator=m,metric='mae_mw',stratum='all_hours',block_days=3)
        table.append([hlabel[h],names[m],sgn(r['observed_effect']),sgn(r['ci_lower']),sgn(r['ci_upper'])])
expected.append(table)
table=[['Horizon','Block days','Difference','95% lower','95% upper']]
for h in (4,12,96):
    for block in (1,3,7):
        r=select(boot,horizon_steps=h,kind='point',candidate='Ridge',comparator='ExtraTrees',metric='mae_mw',stratum='all_hours',block_days=block)
        table.append([hlabel[h],str(block),sgn(r['observed_effect']),sgn(r['ci_lower']),sgn(r['ci_upper'])])
expected.append(table)
table=[['Cohort','Metric','Static','ACI']]
for stratum,label in [('all_hours','All hours'),('daylight','Daylight')]:
    for metric,name,formatter in [('picp','Coverage',pct),('mpiw_mw','Width (MW)',f3),('interval_score_mw','Interval score (MW)',f3)]:
        a=select(interval,horizon_steps=4,model='SARIMA',method='static',stratum=stratum);b=select(interval,horizon_steps=4,model='SARIMA',method='ACI',stratum=stratum)
        table.append([label,name,formatter(a[metric]),formatter(b[metric])])
expected.append(table)
check('PDF byte binding',sha(pdf)==manifest['sha256'])
for rel,value in manifest['source_hashes'].items():check('unchanged source '+rel,sha(ROOT/rel)==value)
norm=lambda value:re.sub(r'\s+',' ',value or '').strip()
with pdfplumber.open(pdf) as doc:
    check('six pages',len(doc.pages)==6);actual=[]
    for i,page in enumerate(doc.pages,1):
        actual.extend(page.extract_tables())
        chars=page.chars
        check(f'page {i} text within page margins',all(c['x0']>=40 and c['x1']<=page.width-39 and c['top']>=28 and c['bottom']<=page.height-16 for c in chars))
        text=page.extract_text();check(f'page {i} header and footer','STAGE 3 / RESEARCH EVIDENCE' in text and f'{i} / 6' in text)
    check('six complete tables',len(actual)==len(expected)==6)
    for i,(saved,wanted) in enumerate(zip(actual,expected),1):
        check(f'table {i} row count',len(saved)==len(wanted))
        for j,(row,target) in enumerate(zip(saved,wanted)):
            check(f'table {i} source row {j}',[norm(v) for v in row]==target)
reader=PdfReader(pdf);images=[item.image.convert('RGB') for page in reader.pages for item in page.images]
check('three embedded figures',len(images)==3)
for image,name in zip(images,['point_accuracy','interval_performance','aci_sequence']):
    source=Image.open(R/(name+'.png')).convert('RGB')
    check('exact figure RGB '+name,image.size==source.size and image.tobytes()==source.tobytes())
record={'status':'passed','checked_utc':datetime.now(timezone.utc).isoformat(),'pdf_sha256':sha(pdf),'script_sha256':sha(Path(__file__)),
 'checks_passed':len(checks),'checks_failed':0,'tables':6,'data_rows':55,'figures':3,'checks':checks,
 'scope':'Tables independently formatted from raw scientific CSV/JSON; exact embedded RGB pixels; page count, text bounds, headers/footers. Visual interpretation is recorded separately.'}
(R/'pdf_source_validation.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:record[k] for k in ['status','checks_passed','checks_failed','data_rows','figures']}))
