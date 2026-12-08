"""Process-local downstream seed policy with the Main evaluation protocol.

Each seed has its own process, output directory and model/config identity. This
context overrides only task ``settings()['seed']``. The existing task entries
therefore seed the new forecasting head and LP dropout, and the existing neural
engine shuffles epochs with PCG64(seed + epoch). It does not alter a frozen
checkpoint, cache membership, classifier CV or zero-shot scoring.

Use around planning, execution and collection of the entire seed run. This is
not a thread scheduler: different seeds run in different OS processes.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps


_CURRENT_SEED=ContextVar('ema_main_downstream_evaluation_seed',default=None)


def validate_seed(seed):
    """Use a nonnegative 32-bit integer accepted by all recorded RNG policies."""
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError('Evaluation seed must be an integer in [0, 2**32)')
    return seed


def current_seed():
    return _CURRENT_SEED.get()


def seed_metadata(seed):
    """Plain metadata; the original metrics CSV columns remain unchanged."""
    return dict(
        evaluation_seed=validate_seed(seed),
        scope='downstream fitting only; one shared frozen pretraining checkpoint',
        forecast_head='existing task entry torch.manual_seed(seed) before model/head construction',
        anomaly_lp='existing task entry torch.manual_seed(seed) before head fitting',
        neural_epoch_order='PCG64(seed + zero-based epoch)',
        classification_svm=dict(kernel='rbf',cv_scope='official TRAIN only',cv_shuffle=False,
            seed_effect='none under the unchanged deterministic CV protocol'),
        zero_shot=dict(fit_performed=False,seed_effect='none; checkpoint and inputs are fixed'),
    )


def _seeded_settings(original,seed):
    @wraps(original)
    def configured(*args,**kwargs):
        # Preserve every original configuration field and its meaning. In
        # particular, do not turn on SVM shuffling or change data partitions.
        return dict(original(*args,**kwargs),seed=seed)
    return configured


@contextmanager
def evaluation_seed(seed):
    """Temporarily parameterize both neural task protocols with one seed.

    The policy itself consumes no random numbers. The task entry points perform
    their original seed calls at the correct head-initialization/fit boundaries,
    and the neural resume state remains authoritative after an interruption.
    Nested contexts and exceptional exits restore the prior task factories.
    """
    seed=validate_seed(seed)
    from moment_base.downstream import forecast,reconstruction
    previous_forecast,previous_reconstruction=forecast.settings,reconstruction.settings
    token=_CURRENT_SEED.set(seed)
    try:
        forecast.settings=_seeded_settings(previous_forecast,seed)
        reconstruction.settings=_seeded_settings(previous_reconstruction,seed)
        yield seed_metadata(seed)
    finally:
        forecast.settings=previous_forecast
        reconstruction.settings=previous_reconstruction
        _CURRENT_SEED.reset(token)
