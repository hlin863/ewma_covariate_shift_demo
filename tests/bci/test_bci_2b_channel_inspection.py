"""Unit tests for the read-only Dataset 2B channel viewer."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.inspect_bci_2b_channels import (
    build_channel_inspection,
    export_inspection,
)


def fake_session():
    # Deliberately permuted to verify use of canonical C3, Cz, C4 ordering.
    return SimpleNamespace(
        subject=1,
        session="01T",
        file_path=Path("B0101T.gdf"),
        channel_names=("EEG-C4", "EEG-C3", "EEG-Cz"),
        sampling_frequency=2.0,
        signals=np.array([
            [4e-6, 3e-6, 2e-6],
            [5e-6, 4e-6, 3e-6],
            [6e-6, 5e-6, 4e-6],
            [7e-6, 6e-6, 5e-6],
        ]),
        times=np.array([0., 0.5, 1., 1.5]),
        n_channels=3,
    )


def test_inspection_matches_extractor_channel_order():
    meta, times, values = build_channel_inspection(
        fake_session(), start_second=0.5, duration=1)
    assert [r["recorded_channel_name"] for r in meta["selected_channels"]] == [
        "EEG-C3", "EEG-Cz", "EEG-C4"
    ]
    assert [r["source_column_index_zero_based"] for r in meta["selected_channels"]] == [
        1, 2, 0
    ]
    np.testing.assert_allclose(times, [0.5, 1.0])
    np.testing.assert_allclose(values, [[4, 3, 5], [5, 4, 6]])


def test_inspection_exports_csv_and_metadata(tmp_path):
    metadata, times, values = build_channel_inspection(fake_session())
    export_inspection(metadata, times, values, tmp_path, plot=False)
    assert (tmp_path / "metadata.json").exists()
    assert "C3_uv,Cz_uv,C4_uv" in (
        tmp_path / "signal_excerpt_uv.csv"
    ).read_text(encoding="utf-8")
    assert "EEG-C3" in (tmp_path / "channels.csv").read_text(encoding="utf-8")


def test_rejects_out_of_range_excerpt():
    with pytest.raises(ValueError, match="beyond the recording"):
        build_channel_inspection(fake_session(), start_second=999)
