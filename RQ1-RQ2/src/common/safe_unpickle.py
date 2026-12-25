"""Restricted unpickler for the archived prefetched_data.pkl.gz (untrusted input).

Only the pandas/numpy globals needed to rebuild a plain DataFrame are allowed;
anything else raises UnpicklingError. Opcode inventory was checked with pickletools
before first load (see reports/PHASE_01_SOURCE_AUDIT.md).
"""
import pickle, sys
ALLOWED = {
 ('pandas.core.frame','DataFrame'),('pandas.core.internals.managers','BlockManager'),
 ('pandas._libs.internals','_unpickle_block'),('numpy._core.numeric','_frombuffer'),
 ('numpy','dtype'),('builtins','slice'),('numpy._core.multiarray','_reconstruct'),
 ('numpy','ndarray'),('pandas.core.indexes.base','_new_Index'),('pandas.core.indexes.base','Index'),
 ('pandas.core.indexes.range','RangeIndex'),
}
class R(pickle.Unpickler):
    def find_class(self, m, n):
        if (m,n) not in ALLOWED: raise pickle.UnpicklingError(f'blocked {m}.{n}')
        return super().find_class(m,n)
def load(path):
    with open(path,'rb') as f: return R(f).load()


def loads(data: bytes):
    """Deserialize bytes with the allow-listed unpickler (pandas/numpy DataFrame globals only)."""
    import io
    return R(io.BytesIO(data)).load()
