"""Validate the evidence contract for an actual saved-notebook visual review.

This checks provenance and coverage. It does not infer visual quality from pixels;
the signed-off observations must come from actual inspection in a notebook viewer.
"""
from pathlib import Path
from research_runtime import ROOT, sha

TABLE_OUTPUTS = {(6, 1), (6, 2), (6, 3), (6, 4), (8, 1), (10, 2),
                 (12, 2), (14, 1), (16, 1), (16, 2), (18, 1), (18, 2), (20, 1)}
FIGURE_OUTPUTS = {(10, 1), (12, 1), (14, 2)}
NARRATIVE_CELLS = {1, 2, 3, 5, 7, 9, 11, 13, 15, 17, 19}


def validate_viewer_review(review, structure, root=ROOT):
    root = Path(root).resolve()
    assert review['status'] == 'passed', 'Native notebook visual review has not passed'
    assert review['review_surface'] == 'original_saved_notebook_in_native_viewer'
    assert review['notebook_visual_review_passed'] is True
    assert review['html_export_visual_review_passed'] is False
    assert review['browser_validation_performed'] is False
    assert review['notebook_edited'] is False and review['code_executed'] is False
    assert review['security_settings_changed_by_assistant'] is False
    assert review['rich_outputs_rendered'] is True
    assert review['reviewed_artifact_hashes'] == structure['artifact_hashes']
    for relative, expected in review['reviewed_artifact_hashes'].items():
        assert sha(root / relative) == expected, relative

    captures = review['capture_hashes']
    assert captures, 'Missing visual evidence'
    for relative, expected in captures.items():
        path = (root / relative).resolve()
        assert path.is_relative_to(root / 'evidence/stage2_audit'), relative
        assert path.suffix.lower() == '.png', relative
        assert sha(path) == expected, relative
        assert path.read_bytes().startswith(b'\x89PNG\r\n\x1a\n'), relative

    def check_observations(items, expected, output_items):
        keys = [(v['cell'], v['output']) if output_items else v['cell'] for v in items]
        assert len(keys) == len(set(keys)), 'Duplicate review coverage'
        assert set(keys) == expected, 'Incomplete or unexpected review coverage'
        for item in items:
            assert item['status'] == 'passed' and item['notes'].strip()
            assert item['captures'], 'Observation has no screenshot evidence'
            assert set(item['captures']).issubset(captures), 'Unbound screenshot'

    check_observations(review['tables'], TABLE_OUTPUTS, True)
    check_observations(review['figures'], FIGURE_OUTPUTS, True)
    check_observations(review['narrative'], NARRATIVE_CELLS, False)
    assert review['cells_accounted_for'] == list(range(1, 21))
    assert review['blocking_findings'] == [], 'Unresolved presentation defect'
    return {'tables': len(TABLE_OUTPUTS), 'figures': len(FIGURE_OUTPUTS),
            'narrative_cells': len(NARRATIVE_CELLS), 'cells': 20,
            'screenshots': len(captures)}
