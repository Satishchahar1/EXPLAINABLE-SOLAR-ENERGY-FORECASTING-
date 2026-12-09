"""Render saved notebook outputs to a review PDF without executing notebook code.

ReportLab draws a new, explicitly labelled PDF presentation. This is not a
browser render and makes no claim about the original HTML or viewer layout.
"""
from pathlib import Path
from html.parser import HTMLParser
from html import escape
from io import BytesIO
import base64
import hashlib
import json
import re
from datetime import datetime, timezone

from PIL import Image as PILImage
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'evidence/stage2_audit'
OUT = ROOT / 'output/pdf/Development_Evidence_Companion_20261014.pdf'
EVIDENCE = ROOT / 'evidence/development_review_closure_20261014/backend_pdf'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def norm(s):
    return str(s).replace('\u2014', '-').replace('\u2013', '-').replace('\u2011', '-').replace('\u2212', '-').replace('\u00a0', ' ')

class SavedTableParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self.section = None
        self.cell = None
        self.row = None
    def handle_starttag(self, tag, attrs):
        if tag in ('thead', 'tbody'): self.section = tag
        if tag == 'tr': self.row = {'section': self.section, 'cells': []}
        if tag in ('td', 'th'):
            a = dict(attrs)
            self.cell = {'text': '', 'rowspan': int(a.get('rowspan', 1)), 'colspan': int(a.get('colspan', 1))}
    def handle_data(self, data):
        if self.cell is not None: self.cell['text'] += data
    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.cell is not None:
            self.cell['text'] = ' '.join(self.cell['text'].split())
            self.row['cells'].append(self.cell)
            self.cell = None
        if tag == 'tr': self.rows.append(self.row); self.row = None
    def grid(self):
        expanded, pending = [], {}
        for ri, row in enumerate(self.rows):
            values, ci = {}, 0
            for col, (end, value) in list(pending.items()):
                if ri < end: values[col] = value
                else: del pending[col]
            for cell in row['cells']:
                while ci in values: ci += 1
                for offset in range(cell['colspan']):
                    values[ci + offset] = cell['text']
                    if cell['rowspan'] > 1: pending[ci + offset] = (ri + cell['rowspan'], cell['text'])
                ci += cell['colspan']
            expanded.append([values.get(col, '') for col in range(max(values) + 1)])
        ncols = max(map(len, expanded))
        expanded = [r + [''] * (ncols-len(r)) for r in expanded]
        headers = sum(r['section'] == 'thead' for r in self.rows)
        return expanded[:headers], expanded[headers:]

def parse_saved_table(value):
    p = SavedTableParser(); p.feed(value)
    return p.grid()

def md_blocks(value):
    blocks, paragraph = [], []
    def flush():
        if paragraph: blocks.append(('p', ' '.join(paragraph))); paragraph.clear()
    for line in value.splitlines():
        if not line.strip(): flush(); continue
        if line.startswith('#'):
            flush(); blocks.append(('h', re.sub(r'^#+\s*', '', line)))
        elif line.startswith('- '):
            flush(); blocks.append(('li', line[2:].strip()))
        elif line.startswith('  ') and blocks and blocks[-1][0] == 'li' and not paragraph:
            blocks[-1] = ('li', blocks[-1][1] + ' ' + line.strip())
        else: paragraph.append(line.strip())
    flush()
    return blocks

def plain_md(value):
    return re.sub(r'\*\*|`', '', value)

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    nbpath = AUDIT / 'Development_Experiment_Companion.ipynb'
    nb = json.loads(nbpath.read_text(encoding='utf-8'))
    structure = json.loads((AUDIT / 'notebook_structure_validation_20261013.json').read_text())
    for path, expected in structure['artifact_hashes'].items():
        assert sha(ROOT / path) == expected, path
    assert len(nb['cells']) == 20
    tables, figures, narratives, codes = {}, {}, {}, []
    for i, cell in enumerate(nb['cells'], 1):
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'markdown': narratives[i] = source
        else:
            assert cell['execution_count'] is not None
            codes.append({'cell': i, 'execution_count': cell['execution_count'], 'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'source_lines': len(source.splitlines()), 'output_count': len(cell['outputs'])})
        for oi, output in enumerate(cell.get('outputs', []), 1):
            assert output['output_type'] != 'error'
            data = output.get('data', {})
            if 'text/html' in data:
                headers, rows = parse_saved_table(''.join(data['text/html']))
                tables[(i, oi)] = {'headers': headers, 'rows': rows}
            if 'image/png' in data: figures[(i, oi)] = base64.b64decode(''.join(data['image/png']))
    assert len(tables) == 13 and sum(len(v['rows']) for v in tables.values()) == 101
    assert len(figures) == 3 and len(narratives) == 11 and len(codes) == 9

    W, H = landscape(A4); M = 38; content = W - 2*M
    c = canvas.Canvas(str(OUT), pagesize=(W, H), pageCompression=1, invariant=1)
    c.setTitle('PVOD Station01 - saved development evidence companion')
    c.setAuthor('LJMU research workspace - technical evidence export')
    ink = colors.HexColor('#17314B'); muted = colors.HexColor('#526172')
    body = ParagraphStyle('body', fontName='Helvetica', fontSize=11, leading=15, textColor=ink, splitLongWords=True)
    tiny = ParagraphStyle('tiny', parent=body, fontSize=9, leading=12, textColor=muted)
    heading = ParagraphStyle('heading', parent=body, fontName='Helvetica-Bold', fontSize=16, leading=20)
    th = ParagraphStyle('th', parent=body, fontName='Helvetica-Bold', fontSize=9.2, leading=11.6, textColor=colors.white)
    td = ParagraphStyle('td', parent=body, fontSize=9.5, leading=11.8)
    pages, y, current = [], 0, None

    def para(text, style=body, gap=10):
        nonlocal y
        value = escape(norm(plain_md(text)))
        p = Paragraph(value, style)
        _, height = p.wrap(content, H)
        assert y-height >= 44, ('paragraph overflow', current['page'], text[:50], y-height)
        p.drawOn(c, M, y-height); y -= height + gap

    def start(title):
        nonlocal y, current
        if current:
            finish()
        current = {'page': len(pages)+1, 'title': title, 'narrative_cells': [], 'tables': [], 'figures': []}
        y = H-70
        c.setFillColor(ink); c.setFont('Helvetica-Bold', 8.5)
        c.drawString(M, H-28, 'PVOD STATION01  /  DEVELOPMENT EVIDENCE')
        c.setFillColor(muted); c.setFont('Helvetica', 8)
        c.drawRightString(W-M, H-28, 'Saved-output PDF | Backend-only review | 14 October 2026')
        c.setStrokeColor(colors.HexColor('#C8D6E2')); c.line(M,H-39,W-M,H-39)
        para(title, ParagraphStyle('title', parent=heading, fontSize=21, leading=26), gap=14)

    def finish():
        c.setStrokeColor(colors.HexColor('#C8D6E2')); c.line(M,34,W-M,34)
        c.setFont('Helvetica',8); c.setFillColor(muted)
        c.drawString(M,22,'Development only - December calibration and January evaluation remain separate.')
        c.drawRightString(W-M,22,f"{current['page']:02d}")
        pages.append(current.copy()); c.showPage()

    def narrative(cell, omit_heading=False):
        current['narrative_cells'].append(cell)
        for kind, value in md_blocks(narratives[cell]):
            if kind == 'h' and omit_heading: continue
            para(('- ' if kind == 'li' else '') + value, heading if kind == 'h' else body, 8)

    def grid(headers, rows, weights=None, small=False):
        nonlocal y
        count = len(headers[0])
        weights = weights or [1]*count
        widths = [content*w/sum(weights) for w in weights]
        dstyle = ParagraphStyle('small',parent=td,fontSize=8.7,leading=11) if small else td
        def cell_text(value, is_header):
            value = escape(norm(value))
            if current['page'] == 19 and is_header:
                value = value.replace('_', '_<br/>')
            return value
        data = [[Paragraph(cell_text(v, ri<len(headers)), th if ri<len(headers) else dstyle) for v in row] for ri,row in enumerate(headers+rows)]
        table = Table(data, colWidths=widths, repeatRows=len(headers), hAlign='LEFT')
        padding = 2 if len(rows) >= 21 else 3
        table.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,len(headers)-1),ink),
            ('VALIGN',(0,0),(-1,-1),'TOP'),
            ('TOPPADDING',(0,0),(-1,-1),padding),('BOTTOMPADDING',(0,0),(-1,-1),padding),
            ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
            ('ROWBACKGROUNDS',(0,len(headers)),(-1,-1),[colors.HexColor('#F0F5F9'),colors.white]),
            ('LINEBELOW',(0,-1),(-1,-1),.4,colors.HexColor('#CBD6E0'))]))
        _, height = table.wrap(content,H)
        assert y-height >= 44, ('table overflow',current['page'],y,height)
        table.drawOn(c,M,y-height); y -= height+15

    def table(cell, output, weights=None, begin=0, end=None, small=False):
        key = (cell,output); t = tables[key]
        end = len(t['rows']) if end is None else end
        para(f"Source: notebook cell {cell}, output {output}. Displayed rows {begin+1}-{end} of {len(t['rows'])}.", tiny, 7)
        grid(t['headers'],t['rows'][begin:end],weights,small)
        current['tables'].append({'cell':cell,'output':output,'first_row':begin,'end_row_exclusive':end})

    def figure(cell, output):
        nonlocal y
        png = figures[(cell,output)]
        im = PILImage.open(BytesIO(png)); iw, ih = im.size
        maxheight = y-50
        scale = min(content/iw,maxheight/ih)
        dw,dh = iw*scale,ih*scale
        c.drawImage(ImageReader(BytesIO(png)), M+(content-dw)/2, y-dh, dw,dh,mask='auto')
        y -= dh+10
        current['figures'].append({'cell':cell,'output':output,'png_sha256':hashlib.sha256(png).hexdigest(),'width_pixels':iw,'height_pixels':ih})

    start('Development evidence: scope and decisions')
    narrative(1)
    para('Export note: This PDF reformats the original executed notebook outputs for direct-file review. It preserves the displayed values and source figures. No notebook code or model was run to create this PDF. It does not certify the separate HTML or native-viewer layout.',tiny)

    start('Methods, temporal boundaries and limitations'); narrative(2)
    start('Reproducibility and saved execution register'); narrative(3)
    grid([['Notebook cell','Saved execution','Source lines','Saved outputs','Source SHA256']],[[str(v['cell']),str(v['execution_count']),str(v['source_lines']),str(v['output_count']),v['source_sha256']] for v in codes],[.8,.9,.8,.9,4],True)
    setup=''.join(nb['cells'][3]['outputs'][0]['data']['text/markdown'])
    para('Saved setup output: '+plain_md(setup),tiny)
    para('The original .ipynb retains all executable source. The source register above accounts for all nine code cells without re-execution.',tiny)

    start('Source identity and independent checks'); narrative(5); table(6,1,[.2,1.5,2.5,2.8],small=True)
    para('The saved notebook abbreviates SHA256 display strings with ellipses. Complete source and artifact hashes are verified and preserved in the linked execution and review manifests.',tiny)
    start('Audit and reproduction evidence')
    table(6,2,[.2,1,1,1.6,1.2]); table(6,3,[.2,2,1,1.8,.9]); table(6,4,[.2,2.2,.7,.7,.7,1.4,1.2])
    para('The native validation-scope display is abbreviated in the original notebook. Its receipt checks first, middle and last saved forecasts for all nine folds, using native prefix filtering and get_forecast with no estimator refits.',tiny)

    start('Common evaluation cohorts'); narrative(7); table(8,1,[.2,1,1.2,1.4,1.8,1.8])
    start('Development comparison: point forecasts'); narrative(9); figure(10,1)
    start('Exact monthly MAE values (MW)'); table(10,2,[1.2,2,1.5,1.5])
    para('Horizon steps 4, 12 and 96 correspond to 1, 3 and 24 hours. This table uses the full October-November comparison cohort; purged selection decisions appear later.',tiny)

    start('Fixed feature ablations: exact MAE values'); narrative(11); table(12,2,[1.1,1.8,1.3,1.3,1.3])
    start('Fixed feature ablations: original figure'); figure(12,1)
    start('Operating strata: rows 1-15'); narrative(13); table(14,1,[.3,.8,.9,1.8,.6,1,.9,.9],end=15)
    start('Operating strata: rows 16-30'); table(14,1,[.3,.8,.9,1.8,.6,1,.9,.9],begin=15)
    para('Both strata pages retain every displayed row, count, represented-day denominator and error metric. MAE and RMSE are in MW.',tiny)
    start('Residual dependence: original figure'); figure(14,2)

    start('Selections frozen before December'); narrative(15); table(16,1,[.2,.8,.9,1.1,.8,1.7,1.7])
    start('Ridge fits and coefficients'); table(16,2,[.3,.8,1.7,.9,1.1,1,1,1])
    para('The final_pre_December rows are frozen development fits. Coefficients describe the fitted stack; they are not causal effects.',tiny)
    start('Selected-tree explanations and interpretation'); narrative(17); table(18,1,[.25,.85,.85,1,.95,1,2])
    start('SHAP groups and additivity'); table(18,2,[.25,.85,.85,1.3,1.8,1.8,1.8])
    para('NaN denotes an absent feature group in the selected model, not zero importance. The table retains the saved rounded values; raw additivity checks use the unrounded evidence.',tiny)

    start('Interpretation and subsequent research'); narrative(19)
    start('Saved notebook runtime and provenance'); table(20,1,[.2,2.4,.7,.7,.7,1.2,1.2,1.3,1.5],small=True)
    para('This runtime table records the original notebook execution. The present PDF export only reads saved outputs; its own runtime and full hashes are in backend_pdf/export_manifest.json.',tiny)
    para('Original notebook SHA256: '+sha(nbpath),tiny)
    para('Coverage: 20 source cells; 11 narrative cells; nine saved executed code cells; 13 rich tables containing 101 displayed data rows; three original embedded figures.',body)
    finish(); c.save()
    assert len(pages)==19
    manifest = {'status':'rendered_pending_visual_review','created_utc':datetime.now(timezone.utc).isoformat(),
        'renderer':'ReportLab direct PDF from saved notebook JSON; no browser/HTML engine/UI',
        'script_sha256':sha(__file__),'pdf_path':str(OUT.relative_to(ROOT)),'pdf_sha256':sha(OUT),
        'source_artifact_hashes':structure['artifact_hashes'],'pages':pages,'page_count':len(pages),
        'notebook_cells':20,'executed_code_cells':codes,'narrative_cells':list(narratives),
        'table_count':len(tables),'displayed_data_rows':101,'figure_count':3,
        'table_content':{f'{i}/{o}':dict(v,content_sha256=digest(v)) for (i,o),v in tables.items()},
        'narrative_plain_blocks':{str(i):[norm(plain_md(v)) for _,v in md_blocks(s)] for i,s in narratives.items()},
        'notebook_code_executed':False,'models_refitted':False,'browser_used':False,'desktop_used':False,
        'December_outcomes_read':False,'January_outcomes_read':False,
        'scope':'Reformatted source-faithful PDF presentation, not original HTML or native-viewer layout.'}
    (EVIDENCE/'export_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({'pdf':str(OUT),'pages':len(pages),'tables':13,'data_rows':101,'figures':3},indent=2))

if __name__=='__main__': main()
