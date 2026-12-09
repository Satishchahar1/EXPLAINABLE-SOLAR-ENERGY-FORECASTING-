"""Independently reconcile the PDF to saved notebook outputs; no model execution."""
from pathlib import Path
from io import BytesIO
from collections import defaultdict
from datetime import datetime, timezone
import base64
import hashlib
import json
import re
import xml.etree.ElementTree as ET

from PIL import Image
from pypdf import PdfReader
import pdfplumber

ROOT = Path(__file__).resolve().parents[1]
E = ROOT/'evidence/development_review_closure_20261014/backend_pdf'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def normalized(s):
    s=str(s).translate(str.maketrans({'\u2013':'-','\u2014':'-','\u2011':'-','\u2212':'-'}))
    return re.sub(r'\s+','',s)

def independent_grid(html):
    element=ET.fromstring(re.search(r'<table\b.*?</table>',html,re.S).group())
    slots={}; header_count=0; rows=[]; row_index=0
    for section in element:
        for row in section.findall('tr'):
            col=0
            for cell in row:
                while (row_index,col) in slots: col+=1
                value=' '.join(''.join(cell.itertext()).split())
                for rr in range(row_index,row_index+int(cell.get('rowspan','1'))):
                    for cc in range(col,col+int(cell.get('colspan','1'))): slots[(rr,cc)]=value
                col+=int(cell.get('colspan','1'))
            row_index+=1
            if section.tag=='thead':header_count+=1
    cols=max(c for r,c in slots)+1
    rows=[[slots.get((r,c),'') for c in range(cols)] for r in range(row_index)]
    return {'headers':rows[:header_count],'rows':rows[header_count:]}

def main():
    checks=[]
    def check(ok,label):
        assert ok,label
        checks.append(label)
    manifest=read(E/'export_manifest.json')
    structure=read(ROOT/'evidence/stage2_audit/notebook_structure_validation_20261013.json')
    check(manifest['source_artifact_hashes']==structure['artifact_hashes'],'Original six-artifact identity map')
    for rel,expected in structure['artifact_hashes'].items():check(sha(ROOT/rel)==expected,'Unchanged source '+rel)
    check(sha(ROOT/'research/render_backend_notebook_review.py')==manifest['script_sha256'],'Renderer identity')
    pdf=ROOT/manifest['pdf_path'];check(sha(pdf)==manifest['pdf_sha256'],'PDF identity')
    notebook=read(ROOT/'evidence/stage2_audit/Development_Experiment_Companion.ipynb')
    reader=PdfReader(str(pdf));check(len(reader.pages)==manifest['page_count']==19,'19 PDF pages')
    texts=[normalized(p.extract_text()) for p in reader.pages]
    tables={}; images={}; narrative=set(); code=[]
    for ci,cell in enumerate(notebook['cells'],1):
        if cell['cell_type']=='markdown':narrative.add(ci)
        else:
            check(cell['execution_count'] is not None,f'Cell {ci} has saved execution')
            source=''.join(cell['source'])
            code.append({'cell':ci,'execution_count':cell['execution_count'],'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'source_lines':len(source.splitlines()),'output_count':len(cell['outputs'])})
        for oi,out in enumerate(cell.get('outputs',[]),1):
            check(out['output_type']!='error',f'Cell {ci} output {oi} has no saved error')
            data=out.get('data',{})
            if 'text/html' in data:tables[(ci,oi)]=independent_grid(''.join(data['text/html']))
            if 'image/png' in data:images[(ci,oi)]=base64.b64decode(''.join(data['image/png']))
    check(len(tables)==13,'13 original rich tables')
    check(sum(len(t['rows']) for t in tables.values())==101,'101 original displayed rows')
    check(len(images)==3,'Three original figures')
    check(code==manifest['executed_code_cells'],'Exact saved code-cell execution register')
    for record in code:check(record['source_sha256'] in texts[2],f"Cell {record['cell']} full source hash in PDF")
    for (ci,oi),table in tables.items():
        saved=manifest['table_content'][f'{ci}/{oi}']
        check(table['headers']==saved['headers'] and table['rows']==saved['rows'],f'Table {ci}/{oi} independently parsed grid equality')

    coverage=defaultdict(list); seen_narrative=[]; seen_images=[]
    for page in manifest['pages']:
        pi=page['page']-1; actual=texts[pi]
        for ci in page['narrative_cells']:
            source=''.join(notebook['cells'][ci-1]['source']).replace('**','').replace('`','')
            for block in re.split(r'\n\s*\n',source):
                clean=re.sub(r'(?m)^\s*#+\s*','',block)
                clean=re.sub(r'(?m)^\s*-\s+','',clean)
                # Bullets and typographic hyphens are presentation-only in prose.
                check(normalized(clean).replace('-','') in actual.replace('-',''),f'Narrative cell {ci} paragraph present on page {pi+1}')
            seen_narrative.append(ci)
        for item in page['tables']:
            key=item['cell'],item['output']; table=tables[key]
            first,end=item['first_row'],item['end_row_exclusive']
            expected=normalized(''.join(v for row in table['headers']+table['rows'][first:end] for v in row))
            check(expected in actual,f'Table {key} exact ordered PDF cell text, rows {first}:{end}')
            coverage[key].extend(range(first,end))
        for item in page['figures']:
            key=item['cell'],item['output']; original=Image.open(BytesIO(images[key])).convert('RGB')
            candidates=[Image.open(BytesIO(v.data)).convert('RGB') for v in reader.pages[pi].images]
            check(any(im.size==original.size and im.tobytes()==original.tobytes() for im in candidates),f'Figure {key} exact PDF RGB pixels')
            check(hashlib.sha256(images[key]).hexdigest()==item['png_sha256'],f'Figure {key} source PNG hash')
            seen_images.append(key)
    check(set(coverage)==set(tables),'All table outputs exported')
    for key,table in tables.items():check(coverage[key]==list(range(len(table['rows']))),f'Table {key} every row exactly once')
    check(sorted(seen_narrative)==sorted(narrative),'All 11 narrative cells exported exactly once')
    check(sorted(seen_images)==sorted(images),'All three figures exported exactly once')
    check(sorted(narrative|{v['cell'] for v in code})==list(range(1,21)),'All 20 cells accounted for')
    setup=''.join(notebook['cells'][3]['outputs'][0]['data']['text/markdown']).replace('**','').replace('`','')
    check(normalized(setup) in texts[2],'Cell 4 setup output preserved')
    with pdfplumber.open(pdf) as pl:
        for i,page in enumerate(pl.pages,1):
            chars=page.chars
            check(bool(chars) and all(ch['x0']>=30 and ch['x1']<=page.width-30 and ch['top']>=10 and ch['bottom']<=page.height-10 for ch in chars),f'Page {i} text within page margins')
    first=read(E/'first_render_hashes.json')
    unchanged=[int(Path(v['Path']).stem.split('-')[-1]) for v in first if sha(v['Path']).upper()==v['Hash']]
    check(unchanged==list(range(1,19)),'First 18 reviewed pages pixel-identical after page 19 header-wrap repair')
    for name in ('notebook_code_executed','models_refitted','browser_used','desktop_used','December_outcomes_read','January_outcomes_read'):
        check(manifest[name] is False,'Export boundary: '+name)
    feature=read(ROOT/'evidence/features/feature_manifest.json')
    check(not feature['december_outcomes_read'] and not feature['january_outcomes_read'],'Saved development holdout boundaries')
    result={'status':'passed_source_fidelity_checks','checked_utc':datetime.now(timezone.utc).isoformat(),
      'script_sha256':sha(__file__),'export_manifest_sha256':sha(E/'export_manifest.json'),
      'pdf_sha256':sha(pdf),'checks_passed':len(checks),'checks_failed':0,'checks':checks,
      'tables':13,'displayed_rows':101,'figures':3,'narrative_cells':11,'accounted_cells':20,
      'page_count':19,'page_render_hashes':{str(p.relative_to(ROOT)):sha(p) for p in sorted(E.glob('page-*.png'))},
      'visual_quality_determined_by_this_script':False,'models_refitted':False,
      'December_outcomes_read':False,'January_outcomes_read':False}
    (E/'source_fidelity_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','checks_passed','checks_failed','tables','displayed_rows','figures','page_count')},indent=2))

if __name__=='__main__':main()
