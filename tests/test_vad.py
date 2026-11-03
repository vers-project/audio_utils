"""Tests for the outer-silence trim (``audio_utils.data.vad.trim_metadata_with_vad``).

Silero is stubbed: the tests fix the islands it reports and check the arithmetic on
``start_s``/``end_s``, which fails silently (valid audio of the wrong span) when wrong.
"""
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

import audio_utils.data.vad as vad_module
from audio_utils.data.vad import trim_metadata_with_vad

SR = 16000


class SileroStub:
    """A Silero stand-in whose ``audio_forward`` returns zeros (B, n_windows)."""

    def reset_states(self):
        pass

    def audio_forward(self, x, sr):
        window = 512 if sr == 16000 else 256
        return torch.zeros(x.shape[0], -(-x.shape[-1] // window))


@pytest.fixture
def wav_file(tmp_path):
    """10 s of audio; the content is irrelevant, the VAD is stubbed."""
    path = tmp_path / "session.wav"
    sf.write(path, np.zeros(10 * SR, dtype="float32"), SR)
    return path


def _stub_islands(monkeypatch, islands_s):
    """Make the VAD report ``islands_s`` (seconds, relative to the audio it is given).

    The fake ``get_speech_timestamps`` reads every window from its model, as Silero's does,
    so the batched VAD's check that all probabilities were replayed still holds.
    """
    silero_vad = pytest.importorskip("silero_vad")

    def fake(audio, model, sampling_rate, **kwargs):
        model.reset_states()
        window = 512 if sampling_rate == 16000 else 256
        for start in range(0, len(audio), window):
            model(audio[start:start + window], sampling_rate)
        return [{"start": round(s * sampling_rate), "end": round(e * sampling_rate)}
                for s, e in islands_s]

    monkeypatch.setattr(silero_vad, "get_speech_timestamps", fake)
    monkeypatch.setattr(vad_module, "load_vad_model", lambda onnx=False: SileroStub())


def test_the_trim_is_relative_to_the_segment_not_the_file(monkeypatch, wav_file):
    """The VAD sees only ``[start_s, end_s)``, so its times must be offset back.

    This is the whole risk of expressing the trim as metadata: the island times come back
    counted from the start of the *region* that was read, while start_s/end_s are counted
    from the start of the *file*.  Forgetting the offset yields a valid-looking span from
    the wrong part of a long session recording.
    """
    _stub_islands(monkeypatch, [(1.0, 2.0), (2.5, 3.0)])
    metadata = pd.DataFrame([{"signal_path": str(wav_file), "start_s": 4.0, "end_s": 8.0}])

    out = trim_metadata_with_vad(metadata, progress=False)

    assert out.loc[0, "start_s"] == pytest.approx(5.0)   # 4.0 + 1.0
    assert out.loc[0, "end_s"] == pytest.approx(7.0)     # 4.0 + 3.0
    assert out.loc[0, "trimmed_head_s"] == pytest.approx(1.0)
    assert out.loc[0, "trimmed_tail_s"] == pytest.approx(1.0)   # 4 s region, ends at 3.0
    assert out.loc[0, "untrimmed_start_s"] == pytest.approx(4.0)
    assert out.loc[0, "untrimmed_end_s"] == pytest.approx(8.0)
    assert out.loc[0, "vad_status"] == "ok"


def test_internal_silence_is_kept(monkeypatch, wav_file):
    """Two islands with a 4 s gap must yield ONE span covering the gap.

    Splicing across an internal pause would join two discontinuous pieces of audio and
    corrupt every frame-level measurement made on the result — and on this corpus the
    pauses are part of the sentence.
    """
    _stub_islands(monkeypatch, [(1.0, 2.0), (6.0, 7.0)])
    metadata = pd.DataFrame([{"signal_path": str(wav_file), "start_s": 0.0, "end_s": 10.0}])

    out = trim_metadata_with_vad(metadata, progress=False)

    assert out.loc[0, "start_s"] == pytest.approx(1.0)
    assert out.loc[0, "end_s"] == pytest.approx(7.0)
    assert out.loc[0, "vad_n_islands"] == 2
    # 2 s of speech inside a 6 s retained span: the gap is inside, not removed.
    assert out.loc[0, "vad_speech_s"] == pytest.approx(2.0)


def test_a_row_with_no_span_columns_spans_its_whole_file(monkeypatch, wav_file):
    _stub_islands(monkeypatch, [(2.0, 5.0)])
    metadata = pd.DataFrame([{"signal_path": str(wav_file)}])

    out = trim_metadata_with_vad(metadata, progress=False)

    assert out.loc[0, "start_s"] == pytest.approx(2.0)
    assert out.loc[0, "end_s"] == pytest.approx(5.0)
    assert out.loc[0, "untrimmed_end_s"] == pytest.approx(10.0)


def test_a_null_span_is_read_per_row_not_per_column(monkeypatch, wav_file):
    """A table mixing a segment index with whole-file rows must work for both.

    ``AudioDataset`` reads these columns per row precisely because concatenating corpora
    leaves them present-but-NaN, and ``float(nan)`` succeeds — so a column-level test
    makes the whole-file path unreachable.  The trim reads them the same way.
    """
    _stub_islands(monkeypatch, [(1.0, 3.0)])
    metadata = pd.DataFrame([
        {"signal_path": str(wav_file), "start_s": 5.0, "end_s": 9.0},
        {"signal_path": str(wav_file), "start_s": np.nan, "end_s": np.nan},
    ])

    out = trim_metadata_with_vad(metadata, progress=False)

    assert out.loc[0, "start_s"] == pytest.approx(6.0)
    assert out.loc[0, "end_s"] == pytest.approx(8.0)
    assert out.loc[1, "start_s"] == pytest.approx(1.0)
    assert out.loc[1, "end_s"] == pytest.approx(3.0)


def test_a_row_with_no_speech_is_marked_not_emptied(monkeypatch, wav_file):
    """Nothing is dropped in the library: a zero-length region would be worse than a flag."""
    _stub_islands(monkeypatch, [])
    metadata = pd.DataFrame([{"signal_path": str(wav_file), "start_s": 2.0, "end_s": 6.0}])

    out = trim_metadata_with_vad(metadata, progress=False)

    assert out.loc[0, "vad_status"] == "no_speech"
    assert out.loc[0, "start_s"] == pytest.approx(2.0)
    assert out.loc[0, "end_s"] == pytest.approx(6.0)
    assert out.loc[0, "end_s"] > out.loc[0, "start_s"]


def test_every_corpus_column_survives_the_trim(monkeypatch, wav_file):
    _stub_islands(monkeypatch, [(1.0, 3.0)])
    metadata = pd.DataFrame([{
        "signal_path": str(wav_file), "start_s": 0.0, "end_s": 5.0,
        "subject_id": 7, "split": "test", "calibration_rms": 0.01, "distance_m": 0.05,
    }])

    out = trim_metadata_with_vad(metadata, progress=False)

    assert out.loc[0, "subject_id"] == 7
    assert out.loc[0, "calibration_rms"] == pytest.approx(0.01)
