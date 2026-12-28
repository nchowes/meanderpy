"""Reading and checking of config files for the command line interface."""

import math
from pathlib import Path

import yaml

SYSTEMS = ('fluvial', 'submarine')
YEAR = 365*24*60*60.0

INTEGERS = {'seed', 'n_bends', 'padding_points', 'steps', 'save_every', 'incision_start_step',
            'lateral_start_step', 'aggradation_start_step'}
CAN_BE_NULL = {'seed', 'cfl_factor', 'area_m', 'start_year', 'end_year'}
CAN_BE_LIST = {'depth_m', 'friction', 'overbank_thickness_m'}
CAN_BE_ZERO = {'seed', 'slope', 'kl_m_per_year', 'kv_m_per_s', 'critical_slope', 'incision_start_step',
               'lateral_start_step', 'aggradation_start_step', 'aggradation_factor', 'overbank_thickness_m',
               'fine_rate_m_per_year', 'coarse_rate_m_per_year', 'start_year', 'end_year', 'sand_thickness_m'}


class ConfigError(ValueError):
    """Raised if there are problems with a config; the message lists all of them."""


def template_text(system):
    """Return the text of the template config for 'fluvial' or 'submarine' systems."""
    return (Path(__file__).parent / 'templates' / f'{system}.yaml').read_text(encoding='utf-8')


def load_config(fname):
    """
    Read a config file, fill in the defaults, and check the values.

    Parameters
    ----------
    fname : str or Path
        Name of the YAML file.

    Returns
    -------
    dict
        Config with all settings.
    """
    try:
        given = yaml.safe_load(Path(fname).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise ConfigError(f'cannot read {fname}: {e}')
    return complete_config(given)


def complete_config(given):
    """Fill in the defaults in a config dictionary and check the values."""
    if not isinstance(given, dict) or given.get('system') not in SYSTEMS:
        raise ConfigError(f"system: must be one of {', '.join(SYSTEMS)}")
    errors = []
    defaults = yaml.safe_load(template_text(given['system']))
    config = _merge(defaults, given, '', errors)
    if not errors: # these checks need valid values
        _check_consistency(config, errors)
    if errors:
        raise ConfigError('\n'.join(errors))
    return config


def saved_times(config):
    """Ages of the channels that will be saved, in years (same calculation as in 'ChannelBelt.migrate')."""
    m = config['migration']
    dt = m['dt_years']*YEAR
    return [0.0] + [(i+1)*dt/YEAR for i in range(m['save_every'], m['steps'], m['save_every'])]


def model_3d_times(config):
    """Ages of the channels that will be used in the 3D model."""
    start, end = config['model_3d']['start_year'], config['model_3d']['end_year']
    return [t for t in saved_times(config) if (start is None or t >= start) and (end is None or t <= end)]


def _merge(defaults, given, prefix, errors):
    merged = dict(defaults)
    for key, value in given.items():
        name = f'{prefix}{key}'
        if key not in defaults:
            errors.append(f'{name}: unknown setting')
        elif isinstance(defaults[key], dict):
            if isinstance(value, dict):
                merged[key] = _merge(defaults[key], value, f'{name}.', errors)
            else:
                errors.append(f'{name}: must be a group of settings')
        elif key == 'enabled':
            if not isinstance(value, bool):
                errors.append(f'{name}: must be true or false')
            merged[key] = value
        elif key == 'area_m' and value is not None:
            if isinstance(value, dict) and set(value) == {'xmin', 'xmax', 'ymin', 'ymax'}:
                merged[key] = {k: _number(k, v, f'{name}.{k}', errors) for k, v in value.items()}
            else:
                errors.append(f'{name}: must have xmin, xmax, ymin and ymax')
        elif key != 'system':
            if value is None and key in CAN_BE_NULL:
                merged[key] = None
            elif isinstance(value, list) and key in CAN_BE_LIST:
                merged[key] = [_number(key, v, f'{name}[{i}]', errors) for i, v in enumerate(value)]
            else:
                merged[key] = _number(key, value, name, errors)
    return merged


def _number(key, value, name, errors):
    if isinstance(value, str): # YAML reads numbers like 1e-12 as text
        try:
            value = float(value)
        except ValueError:
            pass
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        errors.append(f'{name}: must be a number')
    elif key in INTEGERS and value != int(value):
        errors.append(f'{name}: must be a whole number')
    elif key not in ('xmin', 'xmax', 'ymin', 'ymax') and (value < 0 or (value == 0 and key not in CAN_BE_ZERO)):
        errors.append(f"{name}: must be {'zero or more' if key in CAN_BE_ZERO else 'more than zero'}")
    elif key in INTEGERS:
        return int(value)
    return value


def _check_consistency(config, errors):
    m, bed, model = config['migration'], config['migration']['bed_schedule'], config['model_3d']
    if config['seed'] is not None and config['seed'] >= 2**32:
        errors.append('seed: must be less than 2**32')
    if m['save_every'] >= m['steps']:
        errors.append('migration.save_every: must be less than migration.steps, otherwise nothing is saved')
    for name, value in [('channel.depth_m', config['channel']['depth_m']), ('migration.friction', m['friction'])]:
        if isinstance(value, list) and len(value) != m['steps']:
            errors.append(f"{name}: has {len(value)} values, but there are {m['steps']} steps")
    if bed['enabled'] and not (bed['incision_start_step'] <= bed['lateral_start_step'] <= bed['aggradation_start_step']):
        errors.append('migration.bed_schedule: incision, lateral and aggradation steps must be in this order')
    if bed['enabled'] and (config['channel']['slope'] > 0) != (bed['aggradation_factor'] >= 1):
        errors.append('migration.bed_schedule.aggradation_factor: must be 1 or more if the channel has a slope '
                      '(multiplier), and a small rate in m/s if it does not')
    if model['enabled']:
        _check_model_3d(config, errors)


def _check_model_3d(config, errors):
    model = config['model_3d']
    n_times = len(model_3d_times(config))
    thickness = model['overbank_thickness_m']
    if n_times == 0:
        errors.append('model_3d: there are no saved channels between start_year and end_year')
    elif isinstance(thickness, list) and len(thickness) != n_times:
        errors.append(f'model_3d.overbank_thickness_m: has {len(thickness)} values, but the 3D model has {n_times} channels')
    if model['area_m'] is None:
        errors.append('model_3d.area_m: is needed if the 3D model is enabled')
        return
    for low, high in [('xmin', 'xmax'), ('ymin', 'ymax')]:
        n_cells = (model['area_m'][high] - model['area_m'][low])/model['cell_size_m']
        if round(n_cells) < 1 or abs(n_cells - round(n_cells)) > 1e-6:
            errors.append(f'model_3d.area_m: {high} - {low} must be a whole number of cells')
