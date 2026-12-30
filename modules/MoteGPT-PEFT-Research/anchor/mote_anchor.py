"""MoteAnchor-S: train-only layer-local activation sketch for LoRA/NF4 QLoRA.
Research module, no deployed parameter change, no old-model forward after calibrating.
All math FP32/64; no promise of end-to-end retention or accelerator compatibility.
"""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class Sketch:
    # S is feature-space weighted basis; R is reference residual (W - Q) S.
    S: torch.Tensor
    R: torch.Tensor
    denominator: torch.Tensor
    captured_energy: float
    row_count: int
    feature_dim: int

    def to(self, device):
        return Sketch(self.S.detach().to(device), self.R.detach().to(device), self.denominator.detach().to(device),
                      self.captured_energy, self.row_count, self.feature_dim)


def _matrix(t, name):
    if not isinstance(t, torch.Tensor) or t.ndim != 2 or min(t.shape)<=0 or not torch.is_floating_point(t):
        raise ValueError(f'{name} must be a floating 2-D tensor')
    if not torch.isfinite(t).all().item():
        raise ValueError(f'{name} is non-finite')
    return t.detach()



def _positive_scalar(value, name):
    if isinstance(value,bool):raise ValueError(f'{name} must be finite and positive')
    try:out=float(value)
    except (ValueError,TypeError,OverflowError) as e:raise ValueError(f'{name} must be finite and positive') from e
    if not math.isfinite(out) or out<=0:raise ValueError(f'{name} must be finite and positive')
    return out


def validate_sketch(sketch):
    if not isinstance(sketch,Sketch):raise ValueError('expected Sketch')
    S=_matrix(sketch.S,'sketch.S');R=_matrix(sketch.R,'sketch.R');D=sketch.denominator
    if not isinstance(D,torch.Tensor) or D.ndim!=0 or not torch.is_floating_point(D) or not torch.isfinite(D).item() or D.item()<=0:
        raise ValueError('invalid sketch denominator')
    if S.shape[1]!=R.shape[1] or S.device!=R.device or S.device!=D.device:
        raise ValueError('invalid sketch geometry/device')
    if type(sketch.row_count) is not int or sketch.row_count<1 or type(sketch.feature_dim) is not int or sketch.feature_dim!=S.shape[0] or S.shape[1]>min(sketch.row_count,sketch.feature_dim):
        raise ValueError('invalid sketch metadata')
    if isinstance(sketch.captured_energy,bool) or not isinstance(sketch.captured_energy,(float,int)) or not math.isfinite(sketch.captured_energy) or not 0<=sketch.captured_energy<=1+1e-6:
        raise ValueError('invalid captured energy')
    return sketch


@torch.no_grad()
def make_sketch(reference, frozen, activations, *, width=16, residual=True, eps=1e-12):
    """Calibrate with train-only layer input samples (N,d), row-major orientations.

    Return only S = V_k Sigma_k / sqrt(N), R = (W-Q)S or 0, and a scalar.
    Caller owns bounded sampling/capture and data identity. No raw activations are retained.
    """
    reference = _matrix(reference, 'reference'); frozen = _matrix(frozen, 'frozen')
    X = _matrix(activations, 'activations')
    if reference.shape != frozen.shape or reference.shape[1] != X.shape[1] or X.shape[0] < 1:
        raise ValueError('geometry mismatch')
    if type(width) is not int or width < 1 or width > min(X.shape):
        raise ValueError('width must be in [1,min(N,d)]')
    if type(residual) is not bool:raise ValueError('invalid calibration settings')
    eps=_positive_scalar(eps,'eps')
    if reference.device != frozen.device or X.device != reference.device:
        raise ValueError('calibration device mismatch')
    dtype = torch.float64 if reference.dtype == torch.float64 or X.dtype == torch.float64 else torch.float32
    W = reference.to(dtype); Q = frozen.to(dtype); X = X.to(dtype)
    # Thin SVD of sampled rows only. For real large d, use a small bounded reservoir.
    try:_, sigma, Vh = torch.linalg.svd(X, full_matrices=False)
    except RuntimeError as e:raise ValueError('activation SVD failed') from e
    energy = sigma.square().sum()
    if not all(torch.isfinite(v).all().item() for v in (sigma,Vh,energy)) or energy.item() <= eps:
        raise ValueError('nonfinite or empty-energy activation reservoir')
    S = (Vh[:width].T * (sigma[:width] / math.sqrt(len(X)))).contiguous()
    ref_signal = W @ S
    R = ((W-Q) @ S if residual else torch.zeros_like(ref_signal)).contiguous()
    denom = ref_signal.square().sum()
    if not torch.isfinite(ref_signal).all().item() or not torch.isfinite(denom).item() or denom.item() <= eps:
        raise ValueError('nonfinite or degenerate reference signal')
    return validate_sketch(Sketch(S,R,denom,float(sigma[:width].square().sum()/energy),len(X),X.shape[1]))


def anchor_penalty(A, B, sketch, scale):
    """J = ||s B (A S) - R||_F^2 / (||W S||_F^2 + guard).

    Association never materializes the d_out x d_in update matrix BA.
    Only the usual LoRA factors require gradients; sketches are constants.
    """
    _matrix(A,'A');_matrix(B,'B');validate_sketch(sketch)
    if B.shape[1] != A.shape[0]:raise ValueError('bad factor geometry')
    if A.shape[1] != sketch.S.shape[0] or B.shape[0] != sketch.R.shape[0] or sketch.S.shape[1] != sketch.R.shape[1]:
        raise ValueError('sketch mismatch')
    if A.device != B.device or A.device != sketch.S.device or A.device != sketch.R.device:
        raise ValueError('device mismatch')
    scale=_positive_scalar(scale,'scale')
    # Keep anchor loss outside autocast in training. In the FP64 oracle use FP64.
    dtype = torch.float64 if A.dtype == torch.float64 or B.dtype == torch.float64 else torch.float32
    with torch.autocast(A.device.type, enabled=False):
        # Explicitly enforce the sketch-as-constant contract even for a caller
        # supplying a manually constructed Sketch with autograd history.
        S=sketch.S.detach().to(dtype);R=sketch.R.detach().to(dtype);D=sketch.denominator.detach().to(dtype)
        if not all(torch.isfinite(v).all().item() for v in (S,R,D)) or D.item()<=0:
            raise ValueError('sketch conversion overflow/underflow')
        z = (B.to(dtype) @ (A.to(dtype) @ S)) * scale - R
        numerator=z.square().sum();loss=numerator/D
        if not all(torch.isfinite(v).all().item() for v in (z,numerator,loss)):
            raise ValueError('nonfinite derived anchor loss')
        return loss
