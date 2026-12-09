"""Render the reviewed stage-3 evidence; uses the bundled document runtime."""
from pathlib import Path
import json
import hashlib
from html import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'evidence/stage3_20261014';READOUT=BASE/'readout'
payload=json.loads((READOUT/'technical_readout.json').read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for rel,expected in payload['source_hashes'].items():assert sha(ROOT/rel)==expected,rel
DEST=ROOT/'output/pdf/Stage3_Calibration_and_January_Evidence_20261014.pdf'
DEST.parent.mkdir(parents=True,exist_ok=True)
navy=colors.HexColor('#203847');blue=colors.HexColor('#1F5B86');muted=colors.HexColor('#53616C')
styles={
 'title':ParagraphStyle('title',fontName='Helvetica-Bold',fontSize=24,leading=28,textColor=navy,spaceAfter=8),
 'h1':ParagraphStyle('h1',fontName='Helvetica-Bold',fontSize=18,leading=22,textColor=navy,spaceAfter=10),
 'h2':ParagraphStyle('h2',fontName='Helvetica-Bold',fontSize=11,leading=15,textColor=blue,spaceBefore=10,spaceAfter=5),
 'body':ParagraphStyle('body',fontName='Helvetica',fontSize=9.5,leading=13.2,textColor=navy,spaceAfter=7),
 'small':ParagraphStyle('small',fontName='Helvetica',fontSize=8.3,leading=11.2,textColor=muted,spaceAfter=6),
 'cell':ParagraphStyle('cell',fontName='Helvetica',fontSize=8.5,leading=10.6,textColor=navy),
 'head':ParagraphStyle('head',fontName='Helvetica-Bold',fontSize=8.5,leading=10.6,textColor=colors.white),
}
W=A4[0]-84;story=[];tables={t['id']:t for t in payload['tables']};figures={f['id']:f for f in payload['figures']}
def para(text,style='body'):
    story.append(Paragraph(escape(text),styles[style]))
def table(key,widths):
    t=tables[key];para(t['title'],'h2')
    data=[[Paragraph(escape(x),styles['head']) for x in t['headers']]]
    data += [[Paragraph(escape(x),styles['cell']) for x in row] for row in t['rows']]
    obj=Table(data,colWidths=[w*W/sum(widths) for w in widths],repeatRows=1,hAlign='LEFT')
    obj.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),blue),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#F2F5F7')]),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
        ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
        ('GRID',(0,0),(-1,-1),.3,colors.HexColor('#D9E0E4'))]))
    story.append(obj);story.append(Spacer(1,5))
def figure(key):
    f=figures[key]
    with PILImage.open(f['png']) as im:ratio=im.height/im.width
    story.append(Image(f['png'],width=W,height=W*ratio));story.append(Spacer(1,4));para(f['caption'],'small')
def page(title):
    if story:story.append(PageBreak())
    para(title,'h1')

para('Locked January Evaluation','title')
para('Station01 PV forecasting | December calibration and January 2019 test','h2')
para('Technical evidence companion | 14 October 2026','small')
para('Completed: calibration, one frozen test evaluation, independent numerical verification and a reproducible evidence package. This is research support material for the learner; it is not assessed thesis prose.')
para('49 preflight tests passed. December: 386 independent checks passed. January: 42,452 independent checks passed. Zero failures in the final checks. No estimator fits, parameter refits or model reselection occurred in this stage.')
para('Study and access boundary','h2')
para('PVOD v1.0 Version 4, Station01, 20 MW, 15-minute sampling, Asia/Shanghai. Training/selection remains August-November 2018; calibration uses December; the test is January 2019. All work used direct backend file access.')
para('Both December and January contain 2,976 valid, unique timestamps without missing source rows or invalid power values. January retains all 2,976 targets at each of the three horizons, including 1,198 daylight and 1,778 night targets. NWP numeric values were not parsed.')
table('calibration',[46,90,60,47,36,44,76])
para('Each score is the absolute error of a clipped point forecast. Radius uses the exact ceil((n+1)*0.90) order statistic. Labels are strictly earlier than 31 December 23:00, 21:00 and 00:00 for 1 h, 3 h and 24 h respectively. Each cutoff equals the earliest January forecast origin for its horizon; retained calibration labels are strictly earlier.','small')
para('Frozen primary recipients: SARIMA at 1 h, Ridge at 3 h, Extra Trees at 24 h. Secondary comparisons include Ridge and the development-selected strongest tree; January outcomes did not alter these choices.','small')

page('Point-forecast performance')
figure('point_accuracy')
table('point',[155,65,65,65])
para(payload['findings'][0])
para(payload['findings'][1])
para('Point-metric file contains all 189 model/horizon/stratum records: MAE, RMSE, MBE and capacity-normalized MAE. Positive MBE means overprediction. The daylight, night and ramp cohorts use the predeclared common target set and frozen ramp thresholds.','small')

page('Interval coverage and width')
figure('interval_performance')
table('interval',[136,46,63,63,63,63])
para(payload['findings'][2])
para('PICP is the fraction of targets within inclusive interval endpoints. Width is in MW. Intervals are clipped to [0,20] MW; unbounded endpoints are also retained in the source files. Full results include coverage gap, mean width and the 90% interval score across nine strata.','small')

page('Paired uncertainty in model differences')
para('Negative differences favor Ridge; positive differences favor its comparator. Bounds are paired percentile intervals from 2,000 nonwrapping moving-day block draws. The primary block length is three days; one and seven days are prespecified sensitivities.','small')
table('bootstrap',[48,128,73,73,73])
table('sensitivity',[65,65,85,85,85])
para('All values are MAE differences in MW, shown to four decimals. At 1 h and 3 h, the Ridge-minus-Extra-Trees interval remains above zero across all three block lengths. At 24 h, all three intervals include zero. These are descriptive comparisons, conditional on the frozen fitted models and one test month; no familywise multiplicity adjustment was made.','small')

page('Delayed adaptive conformal inference')
figure('aci_sequence')
table('aci',[72,143,75,75])
para(payload['findings'][3])
alpha=payload['aci_alpha'];count=payload['counts']
para(f"All {count['aci_feedback_records']:,} issued intervals received exactly one matured feedback event. No missing-feedback updates, projection hits, full-range intervals or singleton intervals occurred. Issued alpha ranged from {alpha['min']:.3f} to {alpha['max']:.3f}; after final feedback it was {alpha['after_last_feedback']:.3f}.",'small')

page('Verification, limits and continuation')
para('What was independently checked','h2')
para('Exact source-month values and timestamp grids; direct feature windows and variance arithmetic; native saved-tree forecasts and Ridge equations; first, middle and last native SARIMA prefix forecasts for each horizon in each month (18 checks); all calibration scores and ranks; all point/interval metric rows; all 2,976 ACI issuance/feedback events; frozen artifact hashes.')
para('Every saved bootstrap day index and percentile bound was checked. Effect values for draws 0, 999 and 1999 were rebuilt from explicit row arrays for every comparison, stratum, metric and block length. The remaining draws were not separately reconstructed row by row. This sample scope is part of the verification receipt.','small')
para(f"Package contains {count['point_metric_rows']} point-metric rows, {count['interval_metric_rows']} interval-metric rows and {count['bootstrap_rows']:,} bootstrap summaries, each with 2,000 retained effect draws. Inference peak working set was {count['peak_inference_rss_mb']:.1f} MB, with at most eight logical CPUs and serial BLAS.",'small')
para('Limits that must accompany the results','h2')
for i,lim in enumerate(payload['limitations'],1):para(f'{i}. {lim}','small')
para('Evidence files','h2')
para('Workspace: thesis','small')
para('evidence/stage3_20261014/ contains both freezes, source values, predictions, calibration scores, interval rows, ACI events, metric tables, bootstrap arrays and independent validation receipts. The readout/ subfolder contains figure PNG/SVG files and their plotted data.','small')
para('Resume from CONTINUATION_20261014.txt. Next: literature full-text and claim verification, mapping the verified evidence to RQ1-RQ4/O1-O5, remaining submission requirements, and learner-authored thesis work. Supervisor calls remain with the user.','small')

def chrome(canvas,doc):
    canvas.saveState();w,h=A4
    canvas.setFillColor(blue);canvas.rect(42,h-34,W,3,fill=1,stroke=0)
    canvas.setFont('Helvetica-Bold',8);canvas.setFillColor(navy);canvas.drawString(42,h-49,'STAGE 3 / RESEARCH EVIDENCE')
    canvas.setFont('Helvetica',7.5);canvas.setFillColor(muted)
    canvas.drawString(42,25,'LJMU research workspace | Frozen January evaluation | Technical support material')
    canvas.drawRightString(w-42,25,f'{doc.page} / 6');canvas.restoreState()

doc=SimpleDocTemplate(str(DEST),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=67,bottomMargin=43,
    title='Stage 3 - Calibration and January Evidence',author='Research evidence workspace',pageCompression=1)
doc.build(story,onFirstPage=chrome,onLaterPages=chrome)
manifest={'pdf':str(DEST),'sha256':sha(DEST),'expected_pages':6,'tables':6,'table_rows':sum(len(t['rows']) for t in tables.values()),
    'figures':3,'payload_sha256':sha(READOUT/'technical_readout.json'),'renderer_sha256':sha(Path(__file__)),
    'source_hashes':payload['source_hashes'],'figure_hashes':{f['id']:sha(Path(f['png'])) for f in figures.values()},
    'visual_review_complete':False,'source_reconciliation_complete':False}
(READOUT/'pdf_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'pdf':str(DEST),'expected_pages':6,'table_rows':manifest['table_rows']}))
