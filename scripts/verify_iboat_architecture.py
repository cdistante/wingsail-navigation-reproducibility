#!/usr/bin/env python3
"""Verify the I-Boat architecture article from its archived reviewer evidence."""

import argparse
import csv
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path
import re
import sys


GROUPS = ('saved_routes', 'fixed_traffic', 'adaptive_lookout', 'fixed_predictor', 'transfer')
OTRANTO = tuple(zip(('outbound',) * 4 + ('return',) * 4,
                    ('002', '003', '004', '005', '004', '003', '002', '001')))
UPDATE_SECONDS = 5.0
HASH = re.compile(r'[0-9a-f]{64}\Z')
ROUTE_RESULTS = {
    'brindisi_short': (2, 2, 2030, None, None),
    'brindisi_003': (1, 2, 6000, 242.7, 242.7),
    'brindisi_004': (3, 3, 3820, None, None),
    'costiera': (0, 2, 6000, 245.7, 264.2),
    'otranto_gate': (1, 1, 590, None, None),
    'otranto_003': (2, 2, 1815, None, None),
    'otranto_005': (2, 4, 6000, 674.6, 674.6),
    'naples': (0, 4, 10800, 2158.9, 2158.9),
    'corfu': (0, 3, 10800, 93207.1, 93207.1),
}
TRAFFIC_RESULTS = {
    ('early', 'gamma'): (7125, 102.404, 2.082, '00:04:50', 290),
    ('late', 'gamma'): (37935, 165.615, 1.879, '18:04:50', 290),
    ('opposed-early', 'gamma'): (7510, 86.732, 2.136, '00:05:15', 315),
    ('opposed-late', 'gamma'): (37595, 108.334, 1.804, '18:05:15', 315),
    ('early', 'diffusion'): (7125, 102.404, 2.157, '00:04:50', 290),
    ('late', 'diffusion'): (37935, 165.615, 1.844, '18:04:50', 290),
}
ADAPTIVE_RESULTS = {
    'nominal_planar': (9965, 25.794, 25.794, 1.382),
    'degraded_planar': (7955, 1.281, 8.135, 1.433),
    'precaution_planar': (8335, 4.932, 0.917, 1.794),
    'precaution_coupled': (13395, -1.127, 6.440, 1.810),
}
ADAPTIVE_CAPTURES = {
    'precaution_planar': ((1080, 1935, 2600, 4080, 5155, 6125, 7925, 8335),
                          (46.98, 49.28, 49.56, 47.05, 47.85, 46.98, 46.60, 48.37)),
    'precaution_coupled': ((2425, 3315, 3935, 7245, 8260, 9180, 13045, 13395),
                           (48.88, 49.20, 46.78, 49.14, 48.48, 47.75, 49.51, 48.39)),
}
PREDICTOR_RESULTS = {'planar_predictor': (7190, 98.985, 98.985, 1.435),
                     'coupled_predictor': (13210, 87.600, 109.090, 1.200)}
TRANSFER_RESULTS = {'otranto_20_0910': (0, 8, 14400), 'otranto_22_1720': (3, 8, 14400),
                    'brindisi_21_1440': (0, 2, 14400), 'brindisi_23_1035': (2, 2, 2035)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_inside(base, relative):
    require(isinstance(relative, str) and relative and not Path(relative).is_absolute(),
            f'Invalid group-relative path {relative!r}')
    path = (base / relative).resolve(strict=True)
    require(path.is_relative_to(base) and path.is_file(), f'Invalid evidence file {relative!r}')
    return path


def number(value, where):
    require(not isinstance(value, bool) and value is not None, f'{where}: expected a finite number')
    result = float(value)
    require(isfinite(result), f'{where}: expected a finite number')
    return result


def near(actual, wanted, where, digits=None):
    value = number(actual, where)
    expected = number(wanted, where)
    tolerance = 2e-8 if digits is None else 0.5 * 10 ** -digits + 1e-10
    require(isclose(value, expected, abs_tol=tolerance, rel_tol=0.0),
            f'{where}: received {value:g}, expected {expected:g}')


def verify_manifest(directory):
    manifest = read_json(directory / 'manifest.json')
    require(manifest.get('schema_version') == 1, f'{directory.name}: unsupported manifest')
    records = manifest['sha256']
    require(isinstance(records, dict) and 'runs.json' in records and 'manifest.json' not in records,
            f'{directory.name}: incomplete group manifest')
    actual = {file.relative_to(directory).as_posix() for file in directory.rglob('*') if file.is_file()}
    require(actual == set(records) | {'manifest.json'}, f'{directory.name}: evidence roster differs from manifest')
    for relative, expected in records.items():
        path = resolve_inside(directory, relative)
        require(isinstance(expected, str) and HASH.fullmatch(expected) and sha256(path) == expected,
                f'{directory.name}: checksum mismatch for {relative}')
    return records


def waypoint_pair(value):
    if isinstance(value, str):
        return None, value
    require(isinstance(value, list) and len(value) == 2 and all(isinstance(item, str) and item for item in value),
            f'Invalid route waypoint {value!r}')
    return tuple(value)


def compare_capture_evidence(captures, authoritative, where):
    require(isinstance(authoritative, list) and len(captures) == len(authoritative),
            f'{where}: capture count differs from source audit')
    for i, (capture, source) in enumerate(zip(captures, authoritative), 1):
        description = f'{where} capture {i}'
        require(capture['waypoint'] == source['waypoint'] and capture['phase'] == source['phase'],
                f'{description}: waypoint order differs from source')
        radius = source.get('distance_m', source.get('distance_metres'))
        elapsed = source.get('elapsed_s')
        if elapsed is None:
            elapsed = float(source['step']) * UPDATE_SECONDS
        near(capture['distance_m'], radius, f'{description} distance')
        near(capture['elapsed_s'], elapsed, f'{description} time')


def check_timing_csv(run, path):
    rows = read_csv(path)
    require(rows, f'{path.name}: empty timing record')
    names = rows[0].keys()
    column = next((name for name in ('full_decision_wall_s', 'wall_seconds', 'decision_wall_s',
                                      'native_control_decision_s') if name in names), None)
    if column is None:
        return False
    if 'applied' in names:
        require(all(row['applied'].lower() == 'true' for row in rows),
                f'{run["id"]}: unexpected unexecuted native decision')
    if 'step' in names:
        require([int(row['step']) for row in rows] == list(range(1, len(rows) + 1)),
                f'{run["id"]}: timing sequence has a missing or repeated step')
    values = [number(row[column], f'{run["id"]} timing row') for row in rows]
    require(len(values) == run['decision_count'] and min(values) >= 0.0
            and sum(value >= UPDATE_SECONDS for value in values) == run['decisions_ge_5s'],
            f'{run["id"]}: timing row or overrun count differs from the native ledger')
    near(run['peak_decision_s'], max(values), f'{run["id"]} timing ledger peak')
    return True


def compare_optional(row, primary, pairs, where):
    for canonical, source in pairs:
        if canonical in row and source in primary:
            target = row[canonical]
            evidence = primary[source]
            if target is None or evidence is None:
                require(target is None and evidence is None, f'{where}: inconsistent missing {canonical}')
            else:
                near(target, evidence, f'{where} {canonical}')


def check_sources(group, row, paths):
    files = {path.name: path for path in paths}
    primary_name = 'audit.json' if group in ('saved_routes', 'transfer') else 'summary.json'
    require(primary_name in files, f'{row["id"]}: missing {primary_name} audit')
    primary = read_json(files[primary_name])
    where = f'{group}/{row["id"]}'
    audited_status = primary.get('mission_status', primary.get('status'))
    require(row['status'] == audited_status, f'{where}: mission status differs from the audit')
    arrivals = primary.get('waypoint_arrivals', primary.get('captures'))
    compare_capture_evidence(row['captures'], arrivals, where)
    if 'waypoints.csv' in files:
        compare_capture_evidence(row['captures'], read_csv(files['waypoints.csv']), where)
    compare_optional(row, primary, (
        ('radius_m', 'arrival_radius_metres'), ('radius_m', 'radius_m'),
        ('sailing_s', 'sailing_seconds'), ('sailing_s', 'simulated_seconds'),
        ('decision_count', 'timed_decisions'), ('decision_count', 'timed_attempts'),
        ('decisions_ge_5s', 'decisions_at_or_above_5s'),
        ('peak_decision_s', 'end_to_end_maximum_s'), ('peak_decision_s', 'max_decision_s'),
        ('margin_truth_m', 'minimum_truth_full_plus_reserve_m'), ('margin_truth_m', 'minimum_truth_full_m'),
        ('margin_received_m', 'minimum_report_full_m'),
        ('remaining_to_waypoint_m', 'waypoint_distance_metres'),
    ), where)
    received_key = ('minimum_fused_full_plus_reserve_m' if group == 'adaptive_lookout'
                    else 'minimum_report_full_plus_reserve_m')
    compare_optional(row, primary, (('margin_received_m', received_key),), where)
    if group == 'saved_routes':
        timing = primary['control_timing']
        compare_optional(row, timing, (('decision_count', 'samples'), ('decisions_ge_5s', 'at_or_above_5s'),
                                       ('peak_decision_s', 'max_applied_s')), where)
        experiment = read_json(files['experiment.json'])
        require(experiment.get('route') == row['case'] and primary.get('run_id') == row['id'] and
                primary.get('planner') == row['method'] and
                primary.get('controller') == 'acados-direct' and primary.get('plant') == 'fossen_6dof' and
                primary.get('ais') is False and primary.get('heading_deg') == 45 and
                primary.get('initial_flap_deg') == -10, f'{where}: saved-route configuration mismatch')
        require(len(row['expected_waypoints']) == primary['expected_captures'], f'{where}: route gate count mismatch')
    elif group == 'transfer':
        require(primary['arm'] == 'physics' and primary['case'] == row['case'] and primary['ordered_waypoints'] and
                primary['solver_nx'] == 9 and primary['solver_nu'] == 2 and
                primary['reserve_m'] == 3 and not primary['truth_buffer_violations'] and
                not primary['report_buffer_violations'], f'{where}: transfer audit scope mismatch')
    elif group == 'fixed_traffic':
        require(primary.get('underway_65s_dropouts_verified') is True
                and primary.get('plant_model') == 'fossen_6dof', f'{where}: missing dropout or plant evidence')
    if 'route.json' in files:
        route = read_json(files['route.json'])
        require(route['expected_waypoints'] == row['expected_waypoints'], f'{where}: route receipt differs')
    if 'gate.json' in files and group == 'fixed_traffic':
        gate = read_json(files['gate.json'])
        require(row['launch_utc'].rstrip('Z') == gate['actual_departure_utc'].rstrip('Z') and
                gate['fixed_traffic_and_reporting_clock_verified'] is True, f'{where}: launch or traffic clock differs')
    if 'timing.json' in files:
        timing = read_json(files['timing.json'])
        published_timing = files.get('decision_timing.csv', files.get('native_control_timing.csv'))
        if timing.get('timing_csv_sha256') and published_timing is not None:
            require(sha256(published_timing) == timing['timing_csv_sha256'], f'{where}: native timing hash differs')
        compare_optional(row, timing, (('decision_count', 'attempts'), ('decisions_ge_5s', 'attempts_at_or_above_5s'),
                                       ('peak_decision_s', 'maximum_complete_native_control_decision_s')), where)
    if 'clearance.json' in files and group == 'fixed_predictor':
        compare_optional(row, read_json(files['clearance.json']),
                         (('margin_truth_m', 'configured_truth_centered_minimum_m'),
                          ('margin_received_m', 'configured_model_minimum_m')), where)
    timing_csvs = [path for path in paths if path.name in ('native_control_timing.csv', 'decision_timing.csv', 'timing.csv')]
    if timing_csvs:
        require(any(check_timing_csv(row, path) for path in timing_csvs), f'{where}: no recognized native timing data')
    receipts = [read_json(path) for path in paths if path.name in ('summary.json', 'audit.json', 'timing.json',
                                                                'clearance.json', 'experiment.json', 'execution.json')]
    hashes = {receipt['replay_sha256'] for receipt in [row, *receipts] if receipt.get('replay_sha256')}
    if 'route.json' in files:
        hashes.add(route['source_replay_sha256'])
    require(len(hashes) <= 1 and all(HASH.fullmatch(hash_value) for hash_value in hashes),
            f'{where}: the source receipts disagree on the replay hash')
    for predictor in (record.get('prediction_model', record.get('prediction')) for record in receipts):
        if predictor is not None:
            require(predictor == row['predictor'], f'{where}: predictor differs from run receipt')
    return primary, bool(timing_csvs)


def check_run(group, row, directory, manifest):
    identity = f'{group}/{row["id"]}'
    require(isinstance(row['id'], str) and row['id'] and isinstance(row['case'], str) and row['case'],
            f'{identity}: missing run ID or pairing key')
    require(row['method'] in ('gamma', 'diffusion') and row['predictor'] in ('fossen_3dof', 'fossen_6dof'),
            f'{identity}: invalid planner or predictor')
    require(row['status'] in ('completed', 'step_limit'), f'{identity}: invalid mission status')
    radius = number(row['radius_m'], f'{identity} capture radius')
    elapsed = number(row['sailing_s'], f'{identity} sailing time')
    require(radius in (50, 100) and elapsed > 0.0, f'{identity}: invalid radius or sailing time')
    require(row['controller'] == 'acados-direct' and row.get('plant', row.get('plant_model')) == 'fossen_6dof',
            f'{identity}: wrong primary controller or execution plant')
    near(row.get('control_interval_s', row.get('control_s')), UPDATE_SECONDS, f'{identity} control interval')
    if group != 'saved_routes':
        near(row.get('steering_reserve_m', row.get('margin_reserve_m')), 3, f'{identity} steering reserve')
    expected = tuple(map(waypoint_pair, row['expected_waypoints']))
    captures = row['captures']
    require(expected and len(captures) <= len(expected) and
            (row['status'] == 'completed') == (len(captures) == len(expected)),
            f'{identity}: mission completion and route prefix disagree')
    previous = -1.0
    for capture, (phase, waypoint) in zip(captures, expected):
        require(capture['waypoint'] == waypoint and (phase is None or capture['phase'] == phase),
                f'{identity}: capture does not match the ordered GPX prefix')
        distance = number(capture['distance_m'], f'{identity} distance at capture')
        moment = number(capture['elapsed_s'], f'{identity} time at capture')
        require(0.0 <= distance <= radius + 1e-8 and 0.0 <= moment <= elapsed and moment > previous,
                f'{identity}: capture outside its radius or chronological order')
        previous = moment
    if row['status'] == 'completed':
        near(previous, elapsed, f'{identity} final capture and finish')
    count, overruns = row['decision_count'], row['decisions_ge_5s']
    peak = number(row['peak_decision_s'], f'{identity} decision peak')
    require(type(count) is int and type(overruns) is int and count > 0 and 0 <= overruns <= count and peak >= 0.0
            and (peak >= UPDATE_SECONDS) == bool(overruns), f'{identity}: inconsistent decision timing')
    near(count * UPDATE_SECONDS, elapsed, f'{identity} applied decision intervals')
    for key in ('margin_truth_m', 'margin_received_m'):
        if group == 'saved_routes':
            require(row[key] is None, f'{identity}: traffic-free runs do not have a clearance margin')
        else:
            number(row[key], f'{identity} {key}')
    records = row['source_records']
    require(isinstance(records, list) and records and len(set(records)) == len(records)
            and all(name in manifest for name in records), f'{identity}: unbound source files')
    for field, binding in row.get('source_key_bindings', {}).items():
        if 'file' in binding:
            require(binding['file'] in records, f'{identity}: provenance binding outside its evidence records')
        else:
            require('value' in binding and binding['value'] == row[field] and binding.get('reason'),
                    f'{identity}: missing provenance for {field}')
    return check_sources(group, row, [resolve_inside(directory, name) for name in records])


def aggregate(rows):
    return dict(runs=len(rows), finishes=sum(row['status'] == 'completed' for row in rows),
                captures=sum(len(row['captures']) for row in rows),
                expected_captures=sum(len(row['expected_waypoints']) for row in rows),
                decisions=sum(row['decision_count'] for row in rows),
                decisions_ge_5s=sum(row['decisions_ge_5s'] for row in rows),
                peak_decision_s=max(row['peak_decision_s'] for row in rows),
                minimum_truth_m=min((row['margin_truth_m'] for row in rows if row['margin_truth_m'] is not None), default=None),
                minimum_received_m=min((row['margin_received_m'] for row in rows if row['margin_received_m'] is not None), default=None))


def check_routes(rows, audits):
    index = {(row['case'], row['method']): row for row in rows}
    require(len(rows) == len(index) == 18, 'The saved-route matrix must contain 18 distinct arms')
    summary = {}
    for method, peak in (('gamma', 0.047), ('diffusion', 0.034)):
        for route, (captures, expected, seconds, gamma_end, diffusion_end) in ROUTE_RESULTS.items():
            row = index[route, method]
            require(len(row['captures']) == captures and len(row['expected_waypoints']) == expected and
                    row['sailing_s'] == seconds and row['radius_m'] == (100 if route in ('naples', 'corfu') else 50)
                    and row['predictor'] == 'fossen_3dof', f'{route}/{method}: differs from the route table')
            if captures < expected:
                near(audits[row['id']]['waypoint_distance_metres'], gamma_end if method == 'gamma' else diffusion_end,
                     f'{route}/{method} distance to next mark', 1)
            left = audits[index[route, 'gamma']['id']]
            right = audits[index[route, 'diffusion']['id']]
            require(all(left[key] == right[key] for key in ('departure', 'radius_m', 'cap_s', 'dt_s', 'scope')),
                    f'{route}: the paired forcing and cap settings differ')
        arms = [row for row in rows if row['method'] == method]
        short = aggregate([row for row in arms if row['radius_m'] == 50])
        require((short['finishes'], short['runs'], short['captures'], short['expected_captures']) == (4, 7, 11, 16),
                f'{method}: the short-route totals differ from the manuscript')
        summary[method] = aggregate(arms)
        near(summary[method]['peak_decision_s'], peak, f'{method} saved-route peak', 3)
    require(sum(s['decisions'] for s in summary.values()) == 19142, 'Saved-route timing count differs from the manuscript')
    return summary


def check_otranto(row):
    require(tuple(map(waypoint_pair, row['expected_waypoints'])) == OTRANTO and row['radius_m'] == 50
            and row['status'] == 'completed', f'{row["id"]}: incomplete or incorrect Otranto round trip')


def check_fixed_traffic(rows, audits, directory, manifest):
    require(len(rows) == 6, 'The fixed-traffic matrix must contain six arms')
    table_rows = read_csv(require_group_record(directory, manifest, 'paired_parallel_deadline.csv'))
    table = {row['case']: row for row in table_rows}
    require(len(table_rows) == len(table) == 6 and table.keys() == audits.keys(), 'Fixed-traffic paired table differs from roster')
    found = set()
    fixed_inputs = {}
    for row in rows:
        check_otranto(row)
        tag = row['id'].rsplit('/', 1)[-1]
        tag = tag.removesuffix('-physics').removesuffix('-diffusion-forecast')
        key = tag, row['method']
        require(key not in found, f'Fixed-traffic duplicate {key}')
        found.add(key)
        seconds, margin, peak, launch, wait = TRAFFIC_RESULTS[key]
        require(row['predictor'] == 'fossen_3dof' and row['sailing_s'] == seconds,
                f'{row["id"]}: fixed-traffic time or predictor mismatch')
        for field in ('margin_truth_m', 'margin_received_m'):
            near(row[field], margin, f'{row["id"]} {field}', 3)
        near(row['peak_decision_s'], peak, f'{row["id"]} peak', 3)
        near(audits[row['id']]['gate_wait_seconds'], wait, f'{row["id"]} protected wait')
        if row.get('launch_utc') is not None:
            require(row['launch_utc'].split('T')[1][:8] == launch, f'{row["id"]}: unexpected launch UTC')
        source = table[row['id']]
        require(source['after_mission_status'] == row['status'] and int(source['after_parallel_jobs']) == 8 and
                source['after_both_65_s_ais_dropouts'] == 'True' and
                source['after_capture_order'] == ' → '.join(f'{phase} {mark}' for phase, mark in OTRANTO),
                f'{row["id"]}: parallel table order, status or protocol mismatch')
        for field, column in (('sailing_s', 'after_sailing_seconds'), ('decision_count', 'after_decision_attempts'),
                              ('decisions_ge_5s', 'after_decisions_at_or_above_5s'),
                              ('peak_decision_s', 'after_max_decision_s'), ('margin_truth_m', 'after_truth_margin_m'),
                              ('margin_received_m', 'after_report_margin_m')):
            near(row[field], source[column], f'{row["id"]} paired table {field}')
        files = {Path(relative).name: relative for relative in row['source_records']}
        clearance = read_json(require_group_record(directory, manifest, files['clearance.json']))
        gate = read_json(require_group_record(directory, manifest, files['gate.json']))
        hashes = tuple(clearance[key] for key in ('truth_fixture_sha256', 'truth_trace_sha256',
                       'underway_truth_fixture_sha256', 'underway_truth_trace_sha256'))
        require(all(HASH.fullmatch(value) for value in hashes), f'{row["id"]}: invalid encounter receipts')
        fixed_inputs[key] = (hashes, gate['traffic_epoch_utc'], gate['actual_departure_utc'])
        counts = audits[row['id']]['negative_action_counts']
        require(all(count == 0 for count in counts.values()), f'{row["id"]}: unexpected clearance breach')
    require(all(fixed_inputs[window, 'gamma'] == fixed_inputs[window, 'diffusion'] for window in ('early', 'late')),
            'Gamma and Diffusion do not share the fixed fixture and clock within a paired window')
    summary = {method: aggregate([row for row in rows if row['method'] == method]) for method in ('gamma', 'diffusion')}
    require((summary['gamma']['decisions'], summary['diffusion']['decisions']) == (18033, 9012),
            'Fixed-traffic manuscript decision counts differ')
    return summary


def require_group_record(directory, manifest, relative):
    require(relative in manifest, f'{directory.name}: unbound comparison record {relative}')
    return resolve_inside(directory, relative)


def check_adaptive(rows, audits, directory, manifest):
    index = {row['id']: row for row in rows}
    require(index.keys() == ADAPTIVE_RESULTS.keys(), 'Unexpected adaptive-lookout roster')
    result = {}
    for key, (seconds, truth, received, peak) in ADAPTIVE_RESULTS.items():
        row, audit = index[key], audits[key]
        check_otranto(row)
        predictor = 'fossen_6dof' if key == 'precaution_coupled' else 'fossen_3dof'
        require(row['method'] == 'gamma' and row['predictor'] == predictor and row['sailing_s'] == seconds
                and row['margin_received_basis'] == 'fused_ais_and_lookout'
                and audit['encounters_completed'] == 8 and audit['registered_contacts'] == 24,
                f'{key}: adaptive scope differs from the paper')
        for field, value in (('margin_truth_m', truth), ('margin_received_m', received), ('peak_decision_s', peak)):
            near(row[field], value, f'{key} {field}', 3)
        if key in ADAPTIVE_CAPTURES:
            times, distances = ADAPTIVE_CAPTURES[key]
            for i, (capture, elapsed, distance) in enumerate(zip(row['captures'], times, distances), 1):
                near(capture['elapsed_s'], elapsed, f'{key} capture {i} time')
                near(capture['distance_m'], distance, f'{key} capture {i} distance', 2)
        files = {Path(relative).name: relative for relative in row['source_records']}
        intervals = read_csv(require_group_record(directory, manifest, files['intervals.csv']))
        require(len(intervals) == row['decision_count'], f'{key}: adaptive interval count differs from timing')
        for field, source in (('margin_truth_m', 'minimum_truth_full_plus_reserve_m'),
                              ('margin_received_m', 'minimum_fused_full_plus_reserve_m')):
            samples = [number(interval[source], f'{key} {source}') for interval in intervals if interval[source] != '']
            near(min(samples), row[field], f'{key} swept ledger minimum {field}')
            counter = 'truth_full_plus_reserve' if field == 'margin_truth_m' else 'fused_full_plus_reserve'
            require(sum(value < 0.0 for value in samples) == audit['negative_action_counts'][counter],
                    f'{key}: clearance intrusion count changed')
        result[key] = dict(aggregate([row]), encounter_exits=audit['encounters_completed'],
                           full_stress_passes=audit['encounters_passing_every_check'],
                           sailing_s=row['sailing_s'], lead_s=audit['minimum_lookout_lead_s'])
    nominal, degraded = audits['nominal_planar'], audits['degraded_planar']
    planned, coupled = audits['precaution_planar'], audits['precaution_coupled']
    for key, expected_lead in (('nominal_planar', 45), ('degraded_planar', 10)):
        audit = audits[key]
        require(audit['lookout_ahead_of_ais_contacts'] == 24 and
                audit['minimum_lookout_lead_s'] == audit['maximum_lookout_lead_s'] == expected_lead,
                f'{key}: lookout lead differs from manuscript')
    require(nominal['encounters_passing_every_check'] == 8 and planned['encounters_passing_every_check'] == 8
            and planned['timed_decisions'] == 1667 and coupled['encounters_with_full_clearance_and_exit'] == 7
            and coupled['encounters_passing_every_check'] == 3 and coupled['negative_action_counts']['truth_full_plus_reserve'] == 1,
            'Adaptive encounter scope, timing count or physical intrusion differs from manuscript')
    worst = coupled['worst_truth_action']
    require((worst['elapsed_s'], worst['phase'], worst['waypoint'], worst['truth_source']) == (4015.0, 'outbound', '005', 'lookout'),
            'Coupled minimum must occur on the pre-AIS outbound 004–005 action ending at 4015 s')
    near(worst['minimum_fused_full_plus_reserve_m'], 6.44, 'Contemporaneous fused margin', 2)
    near(coupled['minimum_truth_nominal_25m_margin_m'], 40.292, 'Coupled nominal margin', 3)
    near(coupled['minimum_truth_hull_margin_m'], 65.29, 'Coupled hull margin', 2)
    near(coupled['minimum_truth_before_first_ais_m'], coupled['minimum_truth_full_plus_reserve_m'],
         'Coupled pre-AIS and overall minimum')
    look = read_json(require_group_record(directory, manifest, 'lookout_comparison.json'))
    common = look['common_truth_buffer']
    near(common['nominal']['margin_m'], 25.794, 'Common allowance, nominal', 3)
    near(common['degraded']['margin_m'], 9.156, 'Common allowance, degraded', 3)
    same_legs = [leg['leg'] for leg in look['legs'] if leg.get('same_realized_triplet')]
    require(same_legs == [1], f'Nominal/degraded traffic matches should be confined to leg one, found {same_legs}')
    cap = read_json(require_group_record(directory, manifest, 'precaution_comparison.json'))['target_leg']
    require(cap['same_realized_triplet'] and (cap['from_waypoint'], cap['to_waypoint']) == ('002', '003'),
            'Expected matched outbound precaution leg')
    from_to_duration = lambda row: row['captures'][1]['elapsed_s'] - row['captures'][0]['elapsed_s']
    near(cap['change_leg_duration_s'], from_to_duration(index['precaution_planar']) -
         from_to_duration(index['degraded_planar']), 'Outbound precaution duration delta')
    near(cap['change_leg_duration_s'], 50, 'Outbound precaution manuscript duration delta')
    near(cap['baseline_minimum_truth_m'], 1.28, 'Outbound leg margin before precaution', 2)
    near(cap['revised_minimum_truth_m'], 6.65, 'Outbound leg margin with precaution', 2)
    near(planned['sailing_seconds'] - degraded['sailing_seconds'], 380, 'Full loop precaution time change')
    pair = read_json(require_group_record(directory, manifest, 'adaptive_predictor_comparison.json'))
    registry = pair['realized_traffic']
    require(registry['common_ids'] == 24 and registry['same_id_set'] and not registry['exact_motion_contact_ids']
            and not registry['identical_absolute_traffic'], 'Adaptive predictor traffic comparison differs')
    near(pair['coupled_minus_baseline_completed_mission_s'],
         coupled['sailing_seconds'] - planned['sailing_seconds'], 'Adaptive predictor time change')
    result['paired_evidence'] = dict(common_truth_nominal_m=common['nominal']['margin_m'],
                                     common_truth_degraded_m=common['degraded']['margin_m'],
                                     matched_lookout_legs=same_legs, shared_predictor_traffic_ids=registry['common_ids'],
                                     equal_predictor_traffic_tracks=len(registry['exact_motion_contact_ids']),
                                     worst_coupled_action_ends_s=worst['elapsed_s'])
    return result


def check_fixed_predictor(rows, directory, manifest):
    index = {row['id']: row for row in rows}
    require(index.keys() == PREDICTOR_RESULTS.keys(), 'Unexpected fixed-predictor roster')
    comparison = read_json(require_group_record(directory, manifest, 'comparison.json'))
    require(tuple(map(tuple, comparison['waypoint_sequence'])) == OTRANTO and
            comparison['shared_utc_and_received_ais_frames'] == 1439, 'Fixed predictor matching evidence changed')
    result = {}
    for key, (seconds, truth, report, peak) in PREDICTOR_RESULTS.items():
        row = index[key]
        check_otranto(row)
        mode, nx = ('3dof', 9) if key == 'planar_predictor' else ('6dof', 16)
        require(row['predictor'] == f'fossen_{mode}' and row['first_action_screen'] == 'fossen_6dof'
                and row['sailing_s'] == seconds,
                f'{key}: fixed predictor configuration or finish differs from paper')
        for field, value in (('margin_truth_m', truth), ('margin_received_m', report), ('peak_decision_s', peak)):
            near(row[field], value, f'{key} {field}', 3)
        reference = comparison['runs'][mode]
        compare_capture_evidence(row['captures'], reference['captures'], key)
        compare_optional(row, reference, (('margin_truth_m', 'minimum_truth_full_plus_reserve_m'),
                         ('margin_received_m', 'minimum_report_full_plus_reserve_m'),
                         ('sailing_s', 'sailing_seconds'), ('peak_decision_s', 'end_to_end_maximum_s')), key)
        require(reference['replay_sha256'] == row['replay_sha256'], f'{key}: comparison replay binding differs')
        files = {Path(relative).name: relative for relative in row['source_records']}
        dimensions = read_json(require_group_record(directory, manifest, files['ocp_dimensions.json']))
        require((dimensions['nx'], dimensions['nu']) == (nx, 2), f'{key}: wrong predictor dimensions')
        history = read_csv(require_group_record(directory, manifest, files['traffic_history.csv']))
        for metric, column in (('margin_truth_m', 'truth_with_reserve_m'), ('margin_received_m', 'projected_with_reserve_m')):
            near(min(number(record[column], column) for record in history if record[column]), row[metric],
                 f'{key} swept {metric}')
        result[key] = dict(aggregate([row]), sailing_s=seconds, states=nx)
    delta = index['coupled_predictor']['sailing_s'] - index['planar_predictor']['sailing_s']
    near(delta, comparison['sailing_time_delta_s'], 'Fixed predictor time delta')
    require(delta == 6020, 'Fixed-predictor time delta differs from manuscript')
    result['coupled_minus_planar_s'] = delta
    return result


def check_transfer(rows, directory, manifest):
    index = {row['case']: row for row in rows}
    require(index.keys() == TRANSFER_RESULTS.keys(), 'Unexpected transfer roster')
    controls = read_csv(require_group_record(directory, manifest, 'physics_controls.csv'))
    control_index = {row['case']: row for row in controls}
    require(len(controls) == 4 and control_index.keys() == index.keys(), 'Transfer control table differs from roster')
    for key, (captures, expected, seconds) in TRANSFER_RESULTS.items():
        row = index[key]
        require(row['arm'] == 'physics' and row['predictor'] == 'fossen_3dof' and row['cap_s'] == 14400
                and row['radius_m'] == 50 and len(row['captures']) == captures
                and len(row['expected_waypoints']) == expected and row['sailing_s'] == seconds,
                f'{key}: transfer case differs from manuscript')
        control = control_index[key]
        near(control['captures'], captures, f'{key} table capture count')
        near(control['sailing_seconds'], seconds, f'{key} table duration')
        near(control['minimum_truth_full_m'], row['margin_truth_m'], f'{key} table physical margin')
    result = aggregate(rows)
    require((result['finishes'], result['captures'], result['expected_captures'], result['decisions']) == (1, 5, 20, 9047),
            'Transfer totals differ from the manuscript')
    near(result['peak_decision_s'], 1.212, 'Transfer peak', 3)
    near(result['minimum_truth_m'], 17.680, 'Transfer truth margin', 3)
    return result


def verify_provenance(directory, manifest):
    path = require_group_record(directory, manifest, 'provenance.json')
    data = read_json(path)
    records = data['records']
    if isinstance(records, dict):
        for relative, row in records.items():
            require(row['published_sha256'] == manifest[relative] and HASH.fullmatch(row['original_sha256'])
                    and not Path(row['original_source']).is_absolute(), f'{directory.name}: invalid provenance for {relative}')
    else:
        for row in records:
            relative = row['publication_record']
            source_hash = row['source_sha256']
            require(relative in manifest and HASH.fullmatch(source_hash)
                    and not Path(row['source_archive_record']).is_absolute(),
                    f'{directory.name}: invalid provenance for {relative}')
            if row['publication_transform'] == 'unchanged bytes':
                require(source_hash == manifest[relative], f'{directory.name}: original and published hashes differ for {relative}')


def verify(root):
    archive = root / 'data' / 'architecture_audits'
    results = {}
    for group in GROUPS:
        directory = (archive / group).resolve(strict=True)
        require(directory.is_relative_to(root), f'{group}: evidence group escapes package')
        manifest = verify_manifest(directory)
        verify_provenance(directory, manifest)
        rows = read_json(directory / 'runs.json')
        require(isinstance(rows, list) and rows, f'{group}: empty run catalog')
        audits, ledgers = {}, 0
        for row in rows:
            row.setdefault('predictor', row.get('prediction_model'))
            require(row['id'] not in audits, f'{group}: duplicate run ID {row["id"]}')
            audits[row['id']], timed = check_run(group, row, directory, manifest)
            ledgers += timed
        overrun_total = sum(row['decisions_ge_5s'] for row in rows)
        require(overrun_total == 0, f'{group}: the published experiment reports a 5 s overrun')
        if group == 'saved_routes':
            summary = check_routes(rows, audits)
        elif group == 'fixed_traffic':
            summary = check_fixed_traffic(rows, audits, directory, manifest)
        elif group == 'adaptive_lookout':
            summary = check_adaptive(rows, audits, directory, manifest)
        elif group == 'fixed_predictor':
            summary = check_fixed_predictor(rows, directory, manifest)
        else:
            summary = check_transfer(rows, directory, manifest)
        results[group] = dict(aggregate(rows), files_verified=len(manifest),
                              native_timing_ledgers_checked=ledgers, detail=summary)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1],
                        help='Package root containing data/architecture_audits')
    parser.add_argument('--json', action='store_true', help='Print machine-readable verified aggregates')
    args = parser.parse_args(argv)
    try:
        results = verify(args.root.resolve(strict=True))
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f'Architecture verification failed: {error}', file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
    else:
        print('I-Boat architecture evidence verified against the manuscript.')
        for group, row in results.items():
            clearance = (f' | truth {row["minimum_truth_m"]:+.3f} m'
                         f' | received {row["minimum_received_m"]:+.3f} m' if row['minimum_truth_m'] is not None else '')
            print(f'{group}: {row["finishes"]}/{row["runs"]} finishes | '
                  f'{row["captures"]}/{row["expected_captures"]} captures | '
                  f'{row["decisions"]:,} decisions | peak {row["peak_decision_s"]:.3f} s{clearance}')
        print('Clearance values use the independently audited published records. '
              'Control ledgers supply the decision counts and peaks.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
