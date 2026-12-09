"""Check the provenance and complete coverage of actual PDF visual observations."""
import json
from pathlib import Path
from research_runtime import ROOT, sha

EXPECTED_TABLES={(6,1),(6,2),(6,3),(6,4),(8,1),(10,2),(12,2),(14,1),(16,1),(16,2),(18,1),(18,2),(20,1)}
EXPECTED_FIGURES={(10,1),(12,1),(14,2)}
EXPECTED_NARRATIVE={1,2,3,5,7,9,11,13,15,17,19}

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def validate_backend_pdf_review(review, structure, root=ROOT):
    root=Path(root).resolve()
    assert review['status']=='passed'
    assert review['review_surface']=='saved_notebook_outputs_in_source_faithful_pdf'
    assert review['backend_pdf_visual_review_passed'] is True
    for field in ('original_native_viewer_review_complete','html_export_visual_review_passed',
                  'browser_used_during_backend_completion','desktop_used_during_backend_completion',
                  'notebook_code_executed','models_refitted','December_outcomes_read','January_outcomes_read'):
        assert review[field] is False,field
    assert review['reviewed_artifact_hashes']==structure['artifact_hashes']
    for rel,expected in review['reviewed_artifact_hashes'].items():assert sha(root/rel)==expected,rel
    assert review['validator_sha256']==sha(__file__)
    for field in ('export_manifest','source_fidelity_validation','pdf','acceptance_clarification'):
        assert sha(root/review[field+'_path'])==review[field+'_sha256'],field
    manifest=read(root/review['export_manifest_path'])
    fidelity=read(root/review['source_fidelity_validation_path'])
    assert fidelity['status']=='passed_source_fidelity_checks' and fidelity['checks_failed']==0
    assert fidelity['checks_passed']==len(fidelity['checks'])==159
    assert fidelity['export_manifest_sha256']==review['export_manifest_sha256']
    assert fidelity['script_sha256']==sha(root/'research/verify_backend_notebook_pdf.py')
    assert manifest['script_sha256']==sha(root/'research/render_backend_notebook_review.py')
    assert manifest['source_artifact_hashes']==structure['artifact_hashes']
    assert manifest['pdf_path']==review['pdf_path']
    assert manifest['pdf_sha256']==fidelity['pdf_sha256']==review['pdf_sha256']
    assert manifest['table_count']==13 and manifest['displayed_data_rows']==101 and manifest['figure_count']==3
    assert manifest['notebook_cells']==20 and len(manifest['executed_code_cells'])==9
    assert review['cells_accounted_for']==list(range(1,21))
    assert len(review['page_observations'])==manifest['page_count']==19
    captures=review['page_render_hashes']
    assert captures==fidelity['page_render_hashes'] and len(captures)==19
    for rel,expected in captures.items():
        p=(root/rel).resolve()
        assert p.is_relative_to(root/'evidence/development_review_closure_20261014/backend_pdf')
        assert p.suffix=='.png' and p.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        assert sha(p)==expected,rel
    tables=set(); figures=[]; narrative=[]
    for observed,page in zip(review['page_observations'],manifest['pages']):
        assert observed['page']==page['page']
        assert observed['status']=='passed' and observed['notes'].strip()
        assert observed['capture_path'] in captures
        assert Path(observed['capture_path']).name==f"page-{page['page']:02d}.png"
        assert observed['coverage']==page
        tables.update((v['cell'],v['output']) for v in page['tables'])
        figures.extend((v['cell'],v['output']) for v in page['figures'])
        narrative.extend(page['narrative_cells'])
    assert tables==EXPECTED_TABLES
    assert set(figures)==EXPECTED_FIGURES and len(figures)==3
    assert set(narrative)==EXPECTED_NARRATIVE and len(narrative)==11
    assert review['blocking_findings']==[]
    return {'pdf_pages':19,'tables':13,'displayed_data_rows':101,'figures':3,
            'narrative_cells':11,'saved_executed_code_cells':9,'cells':20,
            'source_fidelity_checks_passed':159}
