"""Conversion of meanderpy objects to xarray Datasets."""

import numpy as np
import xarray as xr


def channel_belt_to_xarray(chb):
    """
    Convert a ChannelBelt object to an xarray Dataset.

    Centerlines have different numbers of points, so they are stored one after the other along a
    'node' dimension, and 'node_count' gives the number of points in each one.

    Parameters
    ----------
    chb : ChannelBelt
        The ChannelBelt object to be converted.

    Returns
    -------
    xarray.Dataset
        Dataset with channels and cutoffs. A cutoff object can contain several oxbows (if they formed
        during the same time step); each oxbow is stored as a separate cutoff.
    """
    if len(chb.channels) != len(chb.cl_times):
        raise ValueError(f"{len(chb.channels)} channels but {len(chb.cl_times)} cl_times")
    if len(chb.cutoffs) != len(chb.cutoff_times):
        raise ValueError(f"{len(chb.cutoffs)} cutoffs but {len(chb.cutoff_times)} cutoff_times")
    channels = [(ch.x, ch.y, ch.z, ch.W, ch.D, t) for ch, t in zip(chb.channels, chb.cl_times)]
    cutoffs = [(x, y, z, co.W, co.D, t) for co, t in zip(chb.cutoffs, chb.cutoff_times)
               for x, y, z in zip(co.x, co.y, co.z)]
    ds = xr.merge([_lines_to_xarray(channels, 'channel'), _lines_to_xarray(cutoffs, 'cutoff')])
    ds.attrs['source'] = 'meanderpy'
    return ds


def channel_belt_3d_to_xarray(chb_3d, extent=None):
    """
    Convert a ChannelBelt3D object to an xarray Dataset.

    Parameters
    ----------
    chb_3d : ChannelBelt3D
        The ChannelBelt3D object to be converted.
    extent : tuple of float, optional
        Model domain (xmin, xmax, ymin, ymax), as returned by 'build_3d_model'. If not given, the
        x and y coordinates start at 0.

    Returns
    -------
    xarray.Dataset
        Dataset with surfaces ordered from oldest to youngest. Layer i lies between stratigraphic
        surfaces i and i+1. The x and y coordinates are cell centers.
    """
    ny, nx = chb_3d.strat.shape[:2]
    if extent is None:
        extent = (0.0, nx * chb_3d.dx, 0.0, ny * chb_3d.dx)
    xmin, xmax, ymin, ymax = extent
    if abs((xmax - xmin) / chb_3d.dx - nx) >= 1 or abs((ymax - ymin) / chb_3d.dx - ny) >= 1:
        raise ValueError(f"extent {extent} does not match a grid of {nx} x {ny} cells of {chb_3d.dx} m")
    # same mapping as in 'dist_map'; cells are slightly larger than 'dx' if the width of the
    # domain is not a multiple of 'dx':
    cell_size = (xmax - xmin) / nx
    x = xmin + (np.arange(nx) + 0.5) * cell_size
    y = ymax - (ny - np.arange(ny) - 0.5) * cell_size
    codes = sorted(chb_3d.facies_code)
    ds = xr.Dataset(
        data_vars={
            'strat': (('strat_surface', 'y', 'x'), np.moveaxis(chb_3d.strat, 2, 0),
                      _attrs('elevation of stratigraphic surface', 'm')),
            'topo': (('topo_surface', 'y', 'x'), np.moveaxis(chb_3d.topo, 2, 0),
                     _attrs('elevation of topographic surface', 'm')),
            'facies': ('layer', np.ravel(chb_3d.facies).astype('int8'),
                       {'long_name': 'facies code of layer',
                        'flag_values': np.array(codes, dtype='int8'),
                        'flag_meanings': ' '.join(chb_3d.facies_code[c].replace(' ', '_') for c in codes)}),
        },
        coords={
            'x': ('x', x, _attrs('x coordinate of cell center', 'm')),
            'y': ('y', y, _attrs('y coordinate of cell center', 'm')),
        },
        attrs={'source': 'meanderpy', 'model_type': chb_3d.model_type},
    )
    return ds


def _lines_to_xarray(lines, name):
    """Store a list of (x, y, z, W, D, time) tuples in a Dataset; variable names start with 'name'."""
    geometry = {'geometry': f'{name}_geometry'}
    data_vars = {}
    for i, c in enumerate('xyz'):
        nodes = np.concatenate([line[i] for line in lines]) if lines else np.zeros(0)
        data_vars[f'{name}_{c}'] = (f'{name}_node', nodes,
                                    {**_attrs(f'{c} coordinate of {name} centerline', 'm'), 'axis': c.upper()})
    data_vars[f'{name}_node_count'] = (name, np.array([len(line[0]) for line in lines], dtype='int32'),
                                       _attrs(f'number of points in {name} centerline', '1'))
    data_vars[f'{name}_width'] = (name, np.array([line[3] for line in lines], dtype=float),
                                  {**_attrs(f'{name} width', 'm'), **geometry})
    data_vars[f'{name}_depth'] = (name, np.array([line[4] for line in lines], dtype=float),
                                  {**_attrs(f'{name} depth', 'm'), **geometry})
    data_vars[f'{name}_geometry'] = ((), np.int32(0),
                                     {'long_name': f'description of {name} centerline geometry',
                                      'geometry_type': 'line',
                                      'node_count': f'{name}_node_count',
                                      'node_coordinates': f'{name}_x {name}_y {name}_z'})
    time = np.array([line[5] for line in lines], dtype=float)
    # the model uses 365-day years; the standard unit name for these is 'common_year':
    coords = {f'{name}_time': (name, time, _attrs(f'{name} age relative to start of simulation', 'common_year'))}
    return xr.Dataset(data_vars, coords)


def _attrs(long_name, units):
    return {'long_name': long_name, 'units': units}

