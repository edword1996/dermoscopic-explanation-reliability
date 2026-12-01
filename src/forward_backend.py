"""Batched local PyTorch inference. No ONNX Runtime or external telemetry."""
from study_core import *

class FastPredictor:
    def __init__(self,state):
        self.model=state['model']
        savejson({'backend':'PyTorch CPU FP32','model_hash':model_fingerprint(self.model),
                  'torch_version':torch.__version__,'batch_size':32,'threads':CONFIG['threads'],
                  'precision':'float32; no quantization','gradient_backend':'PyTorch/autograd',
                  'onnx_runtime_used':False,'external_telemetry':False,
                  'note':'All interventions recomputed locally after removal of ONNX Runtime.'},R/'forward_backend.json')

    def __call__(self,x):
        return predict_tensor(self.model,x,batch=32)
