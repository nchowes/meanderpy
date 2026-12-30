"""Command line interface: 'meanderpy init' and 'meanderpy run'."""

import json
import os
import platform
import secrets
import time
import warnings
from enum import Enum
from pathlib import Path

import numpy as np

try:
    import h5netcdf
    import typer
    import xarray as xr
    import yaml
except ImportError as e:
    raise SystemExit(f"{e}. The command line interface needs more packages: pip install 'meanderpy[cli]'")

from . import __version__
from .config import ConfigError, SYSTEMS, YEAR, load_config, model_3d_times, template_text
from .meanderpy import ChannelBelt, build_3d_model, generate_initial_channel, plt

SCHEMA_VERSION = 1 # change this if the layout of the output file changes

System = Enum('System', {s: s for s in SYSTEMS}, type=str)
app = typer.Typer(help='Simulate meandering rivers and submarine channels.', no_args_is_help=True)


@app.command()
def init(system: System = typer.Argument(..., help='Type of system.'),
         out: Path = typer.Option('config.yaml', help='Name of the config file.'),
         overwrite: bool = typer.Option(False, '--overwrite', help='Replace an existing file.')):
    """Write a config file with all settings and their default values."""
    _check_output(out, overwrite)
    out.write_text(template_text(system.value), encoding='utf-8')
    typer.echo(f'Wrote {out}', err=True)


@app.command()
def run(config: Path = typer.Argument(..., help='Name of the config file.'),
        out: Path = typer.Option(..., help='Name of the output file (NetCDF).'),
        overwrite: bool = typer.Option(False, '--overwrite', help='Replace an existing file.')):
    """Run a simulation and save the results. Prints a summary in JSON format."""
    _check_output(out, overwrite)
    try:
        settings = load_config(config)
    except ConfigError as e:
        _fail(e)
    datasets, summary = run_model(settings)
    # so that a failed save does not affect an existing file; the name is random, so it is not in use yet:
    temporary = out.with_name(f'{out.name}.{secrets.token_hex(4)}.tmp')
    try:
        xr.DataTree.from_dict(datasets).to_netcdf(temporary, engine='h5netcdf')
        os.replace(temporary, out)
    except OSError as e:
        _fail(f'cannot save {out}: {e}')
    finally:
        temporary.unlink(missing_ok=True)
    for message in summary['warnings']:
        typer.echo(f'Warning: {message}', err=True)
    typer.echo(json.dumps({'output': str(out), **summary}))
    if summary['model_3d_error']:
        _fail(f"the 3D model failed ({summary['model_3d_error']}), but the channel belt was saved; "
              "check that the channel crosses 'area_m'")


def run_model(config):
    """
    Run a simulation.

    Parameters
    ----------
    config : dict
        Complete config, as returned by 'load_config'.

    Returns
    -------
    datasets : dict of xarray.Dataset
        Contents of the output file: '/' (attributes only), '/belt', and '/model_3d' (if enabled).
    summary : dict
        Short description of the run.
    """
    start = time.perf_counter()
    if config['seed'] is None:
        config = {**config, 'seed': secrets.randbelow(2**32)}
    np.random.seed(config['seed'])
    chb, clamped_steps = _migrate(config)
    datasets = {'/belt': chb.to_xarray()}
    messages = []
    m = config['migration']
    if m['bed_schedule']['enabled'] and m['bed_schedule']['incision_start_step'] >= m['steps'] - 1:
        messages.append('the bed schedule never starts, because incision_start_step is not reached')
    model_3d_error = None
    if config['model_3d']['enabled']:
        try:
            datasets['/model_3d'] = _build_model_3d(chb, config)
        except Exception as e: # keep the channel belt
            model_3d_error = f'{type(e).__name__}: {e}'
    summary = {
        'seed': config['seed'],
        'channels': len(chb.channels),
        'cutoffs': datasets['/belt'].sizes['cutoff'],
        'end_year': chb.cl_times[-1], # steps after the last saved channel are not in the output
        'clamped_steps': clamped_steps,
        'has_nan': any(bool(v.isnull().any()) for ds in datasets.values() for v in ds.data_vars.values()),
        'warnings': messages,
        'model_3d_error': model_3d_error,
        'runtime_seconds': round(time.perf_counter() - start, 2),
    }
    datasets['/'] = xr.Dataset(attrs={
        'schema_version': SCHEMA_VERSION,
        'config': json.dumps(config),
        'versions': json.dumps({'meanderpy': __version__, 'python': platform.python_version(),
                                'numpy': np.__version__, 'xarray': xr.__version__}),
        'summary': json.dumps(summary),
    })
    return datasets, summary


def _migrate(config):
    c, m, bed = config['channel'], config['migration'], config['migration']['bed_schedule']
    W = c['width_m']
    deltas = c['point_spacing_widths']*W
    depths = c['depth_m']*np.ones(m['steps'])
    schedule = {}
    if bed['enabled']:
        schedule = dict(autoaggradation=False, t1=bed['incision_start_step'], t2=bed['lateral_start_step'],
                        t3=bed['aggradation_start_step'], aggr_factor=bed['aggradation_factor'])
    ch = generate_initial_channel(W, depths[0], c['slope'], deltas, c['padding_points'], c['n_bends'])
    chb = ChannelBelt(channels=[ch], cutoffs=[], cl_times=[0.0], cutoff_times=[])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        chb.migrate(m['steps'], m['save_every'], deltas, c['padding_points'], m['cutoff_distance_widths']*W,
                    depths, m['friction']*np.ones(m['steps']), m['kl_m_per_year']/YEAR, m['kv_m_per_s'],
                    m['dt_years']*YEAR, m['fluid_density_kg_m3'], Scr=m['critical_slope'],
                    cfl_factor=m['cfl_factor'], **schedule)
    is_cfl = ['CFL' in str(w.message) for w in caught] # there is one CFL warning for each clamped step
    for w, cfl in zip(caught, is_cfl):
        if not cfl:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return chb, sum(is_cfl)


def _build_model_3d(chb, config):
    c, model = config['channel'], config['model_3d']
    W, dx = c['width_m'], model['cell_size_m']
    times = model_3d_times(config)
    area = dict(model['area_m'])
    for low, high in [('xmin', 'xmax'), ('ymin', 'ymax')]:
        width = area[high] - area[low]
        if int(width/dx) < round(width/dx): # avoid losing a cell because of floating point errors
            area[high] += 1e-6*dx
    plt.switch_backend('Agg') # 'build_3d_model' creates figures
    chb_3d, *extent, dists, zmaps = build_3d_model(
        chb, config['system'], h_mud=model['overbank_thickness_m']*np.ones(len(times)), h=model['channel_depth_m'],
        w=W, dx=dx, delta_s=c['point_spacing_widths']*W, dt=config['migration']['dt_years']*YEAR,
        starttime=times[0], endtime=times[-1], diff_scale=model['overbank_length_widths']*W/dx,
        v_fine=model['fine_rate_m_per_year'], v_coarse=model['coarse_rate_m_per_year'],
        bth=model.get('sand_thickness_m'), dcr=model.get('sand_cutoff_depth_m'), **area)
    plt.close('all')
    return chb_3d.to_xarray(extent=extent)


def _check_output(out, overwrite):
    if out.is_dir():
        _fail(f'{out} is a folder')
    if out.exists() and not overwrite:
        _fail(f'{out} already exists; use --overwrite to replace it')
    if not out.parent.is_dir():
        _fail(f'folder {out.parent} does not exist')
    if not os.access(out.parent, os.W_OK):
        _fail(f'folder {out.parent} is not writable')


def _fail(message):
    typer.echo(f'Error: {message}', err=True)
    raise typer.Exit(1)
