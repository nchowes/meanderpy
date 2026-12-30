"""
Tests for the config files and the command line interface.

Run with: pytest tests/test_cli.py -v
"""

import inspect
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

for package in ("xarray", "h5netcdf", "typer", "yaml"):
    pytest.importorskip(package)

import xarray as xr
import yaml
from typer.testing import CliRunner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from meanderpy import cli, meanderpy as mp
from meanderpy.cli import app
from meanderpy.config import SYSTEMS, ConfigError, complete_config, saved_times, template_text

AREA = {"xmin": 1000, "xmax": 3000, "ymin": -1000, "ymax": 1000}


def small_config(system="fluvial", **model_3d):
    return {"system": system, "seed": 1, "channel": {"n_bends": 5}, "migration": {"steps": 21, "save_every": 10},
            "model_3d": model_3d}


def run_cli(tmp_path, config, name="run.nc", *options):
    fname = tmp_path / "config.yaml"
    fname.write_text(yaml.safe_dump(config))
    return CliRunner().invoke(app, ["run", str(fname), "--out", str(tmp_path / name), *options])


class TestConfig:

    @pytest.mark.parametrize("system", SYSTEMS)
    def test_template_is_complete(self, system):
        """The template should be valid and cover all model parameters."""
        template = yaml.safe_load(template_text(system))
        assert complete_config(template) == template == complete_config({"system": system})
        names = {n for group in re.findall(r"\(([\w, ]+)\)", template_text(system)) for n in group.split(", ")}
        params = {p for f in (mp.generate_initial_channel, mp.ChannelBelt.migrate, mp.build_3d_model)
                  for p in inspect.signature(f).parameters}
        missing = params - names - {"self", "chb", "xmin", "xmax", "ymin", "ymax"}
        assert missing == (set() if system == "submarine" else {"bth", "dcr"})

    def test_numbers_without_decimal_point(self):
        """YAML reads 1e-12 as text."""
        config = complete_config({"system": "fluvial", **yaml.safe_load("migration: {kv_m_per_s: 1e-12}")})
        assert config["migration"]["kv_m_per_s"] == 1e-12

    @pytest.mark.parametrize("change, message", [
        ({"sed": 1}, "sed: unknown"),
        ({"channel": {"width_m": -5}}, "channel.width_m: must be more than zero"),
        ({"channel": {"width_m": "wide"}}, "channel.width_m: must be a number"),
        ({"channel": 5}, "channel: must be a group"),
        ({"channel": {"depth_m": [6, 6]}}, "2 values, but there are 1500 steps"),
        ({"migration": {"steps": 10.5}}, "whole number"),
        ({"migration": {"steps": 20}}, "save_every: must be less"),
        ({"migration": {"bed_schedule": {"enabled": True, "incision_start_step": 900}}}, "in this order"),
        ({"channel": {"slope": 0.01}, "migration": {"bed_schedule": {"enabled": True}}}, "aggradation_factor"),
        ({"migration": {"bed_schedule": {"enabled": True, "aggradation_factor": 2}}}, "aggradation_factor"),
        ({"model_3d": {"enabled": "maybe"}}, "true or false"),
        ({"model_3d": {"enabled": True}}, "area_m: is needed"),
        ({"model_3d": {"enabled": True, "area_m": {**AREA, "xmax": 3005}}}, "whole number of cells"),
        ({"model_3d": {"enabled": True, "area_m": AREA, "start_year": 1e6}}, "no saved channels"),
        ({"model_3d": {"enabled": True, "area_m": AREA, "overbank_thickness_m": [1]}}, "3D model has 75 channels"),
        ({"model_3d": {"sand_thickness_m": 4}}, "sand_thickness_m: unknown"),
    ])
    def test_problems_are_reported(self, change, message):
        with pytest.raises(ConfigError, match=re.escape(message)):
            complete_config({"system": "fluvial", **change})

    @pytest.mark.parametrize("config", [None, [], {}, {"system": "lake"}])
    def test_system_is_required(self, config):
        with pytest.raises(ConfigError, match="system"):
            complete_config(config)

    def test_all_problems_are_listed(self):
        with pytest.raises(ConfigError) as e:
            complete_config({"system": "fluvial", "sed": 1, "channel": {"width_m": 0}})
        assert len(str(e.value).splitlines()) == 2


class TestCommands:

    @pytest.mark.parametrize("system", SYSTEMS)
    def test_init(self, system, tmp_path):
        fname = tmp_path / "config.yaml"
        assert CliRunner().invoke(app, ["init", system, "--out", str(fname)]).exit_code == 0
        assert yaml.safe_load(fname.read_text())["system"] == system
        assert CliRunner().invoke(app, ["init", system, "--out", str(fname)]).exit_code == 1

    def test_run_matches_python(self, tmp_path):
        """The command line should give the same result as calling the functions."""
        config = small_config()
        assert run_cli(tmp_path, config).exit_code == 0
        year = 365 * 24 * 60 * 60.0
        np.random.seed(1)
        ch = mp.generate_initial_channel(200, 6, 0.0, 50.0, 100, 5)
        chb = mp.ChannelBelt([ch], [], [0.0], [])
        chb.migrate(21, 10, 50.0, 100, 400.0, 6 * np.ones(21), 0.011 * np.ones(21), 60 / year, 1e-12,
                    0.1 * year, 1000)
        assert chb.cl_times == saved_times(complete_config(config))
        with xr.open_dataset(tmp_path / "run.nc", group="belt", engine="h5netcdf") as ds:
            xr.testing.assert_identical(ds.load(), chb.to_xarray())

    @pytest.mark.parametrize("system", SYSTEMS)
    def test_run_with_3d_model(self, system, tmp_path):
        config = small_config(system, enabled=True, cell_size_m=40, area_m=AREA)
        config["channel"]["slope"] = 0.0
        result = run_cli(tmp_path, config)
        assert result.exit_code == 0, result.output
        with xr.open_dataset(tmp_path / "run.nc", group="model_3d", engine="h5netcdf") as ds:
            assert ds.model_type == system
            assert ds.strat.shape == (7, 50, 50)
            assert (ds.x[0], ds.y[0]) == (1020, -980)

    def test_saved_config_repeats_the_run(self, tmp_path):
        config = small_config()
        config["seed"] = None
        assert run_cli(tmp_path, config, "first.nc").exit_code == 0
        with xr.open_dataset(tmp_path / "first.nc", engine="h5netcdf") as ds:
            saved = json.loads(ds.config)
        assert isinstance(saved["seed"], int)
        assert run_cli(tmp_path, saved, "second.nc").exit_code == 0
        belts = [xr.load_dataset(tmp_path / f, group="belt", engine="h5netcdf") for f in ("first.nc", "second.nc")]
        xr.testing.assert_identical(*belts)

    def test_clamped_steps_are_counted(self, tmp_path):
        config = small_config()
        config["migration"]["kl_m_per_year"] = 1e5
        assert json.loads(run_cli(tmp_path, config).stdout)["clamped_steps"] > 0

    def test_existing_file_is_kept(self, tmp_path):
        (tmp_path / "run.nc").write_text("important")
        assert run_cli(tmp_path, small_config()).exit_code == 1
        assert (tmp_path / "run.nc").read_text() == "important"
        assert run_cli(tmp_path, small_config(), "run.nc", "--overwrite").exit_code == 0

    @pytest.mark.parametrize("start, n_warnings", [(19, 0), (20, 1)])
    def test_warning_if_bed_schedule_never_starts(self, start, n_warnings, tmp_path):
        """With 21 steps, the last step index is 20, and incision starts after 'incision_start_step'."""
        config = small_config()
        config["migration"]["bed_schedule"] = {"enabled": True, "incision_start_step": start}
        result = run_cli(tmp_path, config)
        assert result.exit_code == 0
        assert len(json.loads(result.stdout)["warnings"]) == n_warnings
        assert ("Warning: " in result.stderr) == bool(n_warnings)
        with xr.open_dataset(tmp_path / "run.nc", group="belt", engine="h5netcdf") as ds:
            assert bool((ds.channel_z == 0).all()) == bool(n_warnings) # the bed only moves if it starts

    def test_folder_as_output_fails(self, tmp_path):
        result = run_cli(tmp_path, small_config(), "", "--overwrite")
        assert result.exit_code == 1
        assert "is a folder" in result.stderr

    def test_belt_is_saved_if_3d_model_fails(self, tmp_path):
        area = {**AREA, "ymin": 5000, "ymax": 7000} # the channel is not in this area
        result = run_cli(tmp_path, small_config(enabled=True, cell_size_m=40, area_m=area))
        assert result.exit_code == 1
        assert "3D model" in result.stderr
        assert json.loads(result.stdout)["model_3d_error"]
        with xr.open_datatree(tmp_path / "run.nc", engine="h5netcdf") as tree:
            assert list(tree.children) == ["belt"]

    def test_failed_save_keeps_previous_file(self, tmp_path, monkeypatch):
        def fail(self, fname, **kwargs):
            with open(fname, "w") as f:
                f.write("incomplete")
            raise OSError("disk is full")
        (tmp_path / "run.nc").write_text("important")
        monkeypatch.setattr(xr.DataTree, "to_netcdf", fail)
        result = run_cli(tmp_path, small_config(), "run.nc", "--overwrite")
        assert result.exit_code == 1
        assert "disk is full" in result.stderr
        assert (tmp_path / "run.nc").read_text() == "important"
        assert sorted(os.listdir(tmp_path)) == ["config.yaml", "run.nc"]

    def test_other_files_are_kept(self, tmp_path):
        (tmp_path / "run.nc.tmp").write_text("important")
        assert run_cli(tmp_path, small_config()).exit_code == 0
        assert (tmp_path / "run.nc.tmp").read_text() == "important"
        assert sorted(os.listdir(tmp_path)) == ["config.yaml", "run.nc", "run.nc.tmp"]

    def test_folder_that_is_not_writable_fails_before_the_run(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "run_model", lambda config: pytest.fail("the simulation ran"))
        monkeypatch.setattr(os, "access", lambda path, mode: mode != os.W_OK)
        result = run_cli(tmp_path, small_config())
        assert result.exit_code == 1
        assert "not writable" in result.stderr

    def test_number_of_cells_is_not_affected_by_rounding(self, tmp_path):
        area = {"xmin": 1000, "xmax": 2100, "ymin": -550, "ymax": 550} # 1100/4.4 = 249.99999999999997
        assert int(1100/4.4) == 249
        assert run_cli(tmp_path, small_config(enabled=True, cell_size_m=4.4, area_m=area)).exit_code == 0
        with xr.open_dataset(tmp_path / "run.nc", group="model_3d", engine="h5netcdf") as ds:
            assert (ds.sizes["x"], ds.sizes["y"]) == (250, 250)

    def test_bad_config_fails_without_output(self, tmp_path):
        result = run_cli(tmp_path, {"system": "fluvial", "sed": 1})
        assert result.exit_code == 1
        assert "sed: unknown setting" in result.stderr
        assert not (tmp_path / "run.nc").exists()

    def test_only_json_is_printed(self, tmp_path):
        """Progress bars and messages should not end up in the standard output."""
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(small_config(enabled=True, cell_size_m=40, area_m=AREA)))
        result = subprocess.run([sys.executable, "-c", "from meanderpy.cli import app; app()", "run",
                                 str(tmp_path / "config.yaml"), "--out", str(tmp_path / "run.nc")],
                                cwd=ROOT, capture_output=True, text=True, check=True)
        assert json.loads(result.stdout)["channels"] == 3
