"""Load the corrected, fixed EfficientNet checkpoint without retraining."""
from study_core import *
from classifier_selection import EfficientClassifier

def load_state(include_images=True):
    if include_images:
        manifest, images, masks, labels, roles = load_data()
    else:
        manifest=pd.read_csv(R/'data_manifest.csv')
        images=masks=None
        labels=manifest.label.to_numpy()
        roles={name:np.flatnonzero(manifest.role==name) for name in ['classifier_fit','classifier_validation','selector_pool','locked_test']}
    model = EfficientClassifier(pretrained=False)
    model.load_state_dict(torch.load(R/'study_model_final_corrected.pt', map_location='cpu', weights_only=True))
    model.eval().to(memory_format=torch.channels_last)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    identity = model_fingerprint(model)
    assert identity == json.loads((R/'classifier_evaluation_complete.json').read_text())['model_hash']
    assert float(json.loads((R/'prior_correction.json').read_text())['s_star']) == 0.
    predictions = pd.read_csv(R/'diagnostic_predictions.csv', float_precision='round_trip')
    assert np.array_equal(predictions.row, np.arange(len(manifest)))
    assert np.array_equal(predictions.label, labels)
    assert len(roles['selector_pool']) == 784 and len(roles['locked_test']) == 593
    return dict(model=model, images=images, masks=masks, labels=labels, roles=roles,
                manifest=manifest, probabilities=predictions[['p_0','p_1','p_2']].to_numpy())

if __name__ == '__main__':
    from explain import run_explanations
    state=load_state()
    log('NEW CHECKPOINT',model_fingerprint(state['model']), 'CUDA',torch.cuda.is_available())
    run_explanations(state)
    log('STEP2_MEASUREMENTS_COMPLETE')
