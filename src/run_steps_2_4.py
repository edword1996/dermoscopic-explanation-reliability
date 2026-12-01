"""One frozen ISIC evaluation; optional PH2 applies saved ISIC selectors only."""
import argparse
from current_state import load_state
from study_core import *
import steps_2_4 as steps
from report_steps_2_4 import build_report
from audit_steps_2_4 import audit_inputs, development_sanity, frozen_digest

def main(ph2_root=None):
    complete=R/'isic_evaluation_complete.json'
    state=load_state(include_images=not complete.exists())
    if complete.exists():
        from policy_bundles import load_bundles
        state['candidates']=pd.read_csv(R/'step2_candidates_with_prior_overlap.csv',float_precision='round_trip')
        state['rf_params']=json.loads((R/'step2_rf_selected.json').read_text())['selected']
        steps.install_forest(state['rf_params'])
        state['policy_bundles']=load_bundles()
        steps.freeze_protocol(state)
        assert json.loads(complete.read_text())['frozen_protocol_sha256']==frozen_digest()
        log('Reused completed frozen ISIC evaluation; no test re-evaluation.')
    else:
        assert not (R/'test_evaluation_started.json').exists(), 'Interrupted test evaluation needs inspection; do not blindly run test twice.'
        state=steps.step2(state)
        audit_inputs(state)
        development_sanity(state)
        steps.freeze_protocol(state)
        digest=frozen_digest()
        savejson({'frozen_protocol_sha256':digest,'started_at':time.strftime('%Y-%m-%d %H:%M:%S')},R/'test_evaluation_started.json')
        state=steps.step3_isic(state)
        steps.freeze_protocol(state)
        assert frozen_digest()==digest
        savejson({'frozen_protocol_sha256':digest,'run_ranking_calls':1,'paired_bootstrap_calls':1,
                  'test_n':593,'selector_seeds':CONFIG['selector_seeds']},complete)
    if ph2_root is not None and not (R/'ph2_classification.json').exists():
        digest=frozen_digest()
        steps.step3_ph2(state,ph2_root)
        assert frozen_digest()==digest
        savejson({'status':'complete','n':200,'melanoma_n':40,'selectors_retrained':False,
                  'frozen_protocol_sha256':digest},R/'ph2_status.json')
    elif (R/'ph2_classification.json').exists():
        log('Reused completed PH2 evaluation; no second external evaluation.')
        assert json.loads((R/'ph2_status.json').read_text())['frozen_protocol_sha256']==frozen_digest()
    else:
        savejson({'status':'blocked_missing_archive','expected':'200 images and 40 melanomas',
                  'official_site_http':403,'dropbox_result':'HTML instead of RAR',
                  'source':'https://www.fc.up.pt/addi/ph2%20database.html'},R/'ph2_status.json')
    log('FINAL_SUMMARY',build_report())

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--ph2-root',type=Path)
    args=parser.parse_args();main(args.ph2_root)
