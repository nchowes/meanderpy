"""
Tests for the xarray export.

Run with: pytest tests/test_export.py -v
"""

import os
import subprocess
import sys

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("h5netcdf")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meanderpy import meanderpy as mp


def make_line(n, y):
    return np.arange(float(n)), np.full(n, float(y)), np.linspace(1.0, 0.0, n)


def make_belt(cutoffs=True):
    channels = [mp.Channel(*make_line(n, y), 100.0, 5.0) for n, y in [(4, 0), (6, 1), (5, 2)]]
    chb = mp.ChannelBelt(channels, [], [0.0, 1.0, 2.0], [])
    if cutoffs:
        one, two, three = make_line(3, 7), make_line(2, 8), make_line(4, 9)
        chb.cutoffs = [mp.Cutoff([one[0]], [one[1]], [one[2]], 100.0, 5.0),
                       mp.Cutoff([two[0], three[0]], [two[1], three[1]], [two[2], three[2]], 100.0, 5.0)]
        chb.cutoff_times = [0.5, 1.5]
    return chb


def make_model(model_type="fluvial"):
    sand = "point bar" if model_type == "fluvial" else "channel sand"
    topo = np.arange(2 * 3 * 7.0).reshape(2, 3, 7)
    strat = np.arange(2 * 3 * 5.0).reshape(2, 3, 5)
    return mp.ChannelBelt3D(model_type, topo, strat, np.array([1.0, 2.0, 1.0, 2.0]), {1: sand, 2: "levee"}, 10.0, [])


def get_line(ds, name, i):
    end = ds[f"{name}_node_count"].values.cumsum()[i]
    start = end - ds[f"{name}_node_count"].values[i]
    return [ds[f"{name}_{c}"].values[start:end] for c in "xyz"]


def test_channels_can_be_recovered():
    chb = make_belt()
    ds = chb.to_xarray()
    for i, ch in enumerate(chb.channels):
        for stored, original in zip(get_line(ds, "channel", i), (ch.x, ch.y, ch.z)):
            assert np.array_equal(stored, original)
    assert np.array_equal(ds.channel_time, chb.cl_times)


def test_cutoffs_from_same_time_step_are_separate():
    ds = make_belt().to_xarray()
    assert ds.cutoff_node_count.values.tolist() == [3, 2, 4]
    assert ds.cutoff_time.values.tolist() == [0.5, 1.5, 1.5]
    assert np.array_equal(get_line(ds, "cutoff", 2)[1], np.full(4, 9.0))


def test_model_axes_and_coordinates():
    chb_3d = make_model()
    ds = chb_3d.to_xarray(extent=(1000.0, 1030.0, -500.0, -480.0))
    assert ds.strat.dims == ("strat_surface", "y", "x")
    assert ds.strat.values[4, 1, 2] == chb_3d.strat[1, 2, 4]
    assert ds.topo.values[6, 1, 2] == chb_3d.topo[1, 2, 6]
    assert ds.x.values.tolist() == [1005.0, 1015.0, 1025.0]
    assert ds.y.values.tolist() == [-495.0, -485.0]


def test_extent_that_is_not_a_multiple_of_cell_size():
    # 36 m wide and 3 cells: 'build_3d_model' uses 12 m cells, starting from the upper left corner
    ds = make_model().to_xarray(extent=(0.0, 36.0, 0.0, 25.0))
    assert np.allclose(ds.x, [6.0, 18.0, 30.0])
    assert np.allclose(ds.y, [7.0, 19.0])


def test_extent_that_does_not_match_grid_raises():
    with pytest.raises(ValueError, match="extent"):
        make_model().to_xarray(extent=(0.0, 100.0, 0.0, 20.0))


def test_missing_times_raise():
    chb = make_belt()
    chb.cl_times = chb.cl_times[1:]
    with pytest.raises(ValueError, match="cl_times"):
        chb.to_xarray()
    chb = make_belt()
    chb.cutoff_times = []
    with pytest.raises(ValueError, match="cutoff_times"):
        chb.to_xarray()


def test_works_from_package_folder():
    """The example notebook is in the package folder, so it imports meanderpy.py directly."""
    code = ("import meanderpy as mp, numpy as np; x = np.arange(4.0); assert not mp.__package__;"
            "mp.ChannelBelt([mp.Channel(x, x, x, 1.0, 1.0)], [], [0.0], []).to_xarray();"
            "mp.ChannelBelt3D('fluvial', np.zeros((2, 2, 4)), np.zeros((2, 2, 3)), np.array([1, 2]),"
            "{1: 'point bar', 2: 'levee'}, 1.0, []).to_xarray()")
    subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(mp.__file__), check=True)


@pytest.mark.parametrize("ds", [make_belt().to_xarray(), make_belt(cutoffs=False).to_xarray(),
                                make_model().to_xarray(), make_model("submarine").to_xarray()],
                         ids=["belt", "belt_without_cutoffs", "fluvial", "submarine"])
class TestAllDatasets:

    def test_netcdf_roundtrip(self, ds, tmp_path):
        fname = tmp_path / "data.nc"
        ds.to_netcdf(fname, engine="h5netcdf")
        with xr.open_dataset(fname, engine="h5netcdf") as ds1:
            xr.testing.assert_identical(ds1.load(), ds)

    def test_variables_are_described(self, ds):
        for name, var in ds.variables.items():
            assert "long_name" in var.attrs, name
            assert "units" in var.attrs or "flag_meanings" in var.attrs or "geometry_type" in var.attrs, name
