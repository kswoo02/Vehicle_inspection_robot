"""Stretch 4 dual PhysX LiDAR fusion validation for Isaac Sim 5.1.
Run in Script Editor while simulation is stopped.
"""
import asyncio
import time
import traceback
from pathlib import Path
import numpy as np
import omni.usd
import omni.timeline
import omni.kit.app
from pxr import Gf, UsdGeom, UsdPhysics
from isaacsim.sensors.physx import _range_sensor

ROBOT = '/World/stretch'
BASE = ROBOT + '/base_link'
GROUND = '/World/GroundPlane'
OBSTACLE = '/World/StretchFusionV2TestObstacle'
SENSORS = {side.upper(): ROBOT + '/head_link/lidar_' + side + '_link/PhysX_Lidar' for side in ('left', 'right')}
REPORT = Path.home() / 'stretch4_lidar_fusion_v2_test.txt'
DATA = Path.home() / 'stretch4_lidar_fusion_v2_data'
MIN_RANGE, MAX_RANGE = 0.1, 15.0
MIN_HEIGHT, MAX_HEIGHT = 0.05, 1.8
BINS, SAMPLES = 360, 5
STEP = 2 * np.pi / BINS
ANGLES = np.arange(BINS) * STEP - np.pi
CASES = [('BASELINE', None, 0, 0), ('FRONT', 0, 2, 2), ('BACK', 180, 2, 2), ('LEFT', 90, 2, 2), ('RIGHT', -90, 2, 2), ('LOW_50CM', 0, 1, .5), ('LOW_20CM', 0, 1, .2), ('NEAR_LOW_20CM', 0, .5, .2)]


def path_mask(paths, root):
    return (paths == root) | np.char.startswith(paths, root + '/')


def transform(points, matrix):
    return (np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix, dtype=np.float64))[:, :3]


def fuse_scan(points):
    scan = np.full(BINS, np.inf, dtype=np.float64)
    if len(points):
        angles = np.arctan2(points[:, 1], points[:, 0])
        distances = np.hypot(points[:, 0], points[:, 1])
        indices = np.floor((angles + np.pi) / STEP + .5).astype(int) % BINS
        np.minimum.at(scan, indices, distances)
    # Missing returns are unknown, not certified free space.
    scan[~np.isfinite(scan)] = np.nan
    return scan.astype(np.float32)


def surface_error(points, base_to_cube, cube_world):
    local = np.abs(transform(points, base_to_cube))
    scale = np.linalg.norm(np.asarray(cube_world)[:3, :3], axis=1)
    outside = np.linalg.norm(np.maximum(local - .5, 0) * scale, axis=1)
    inside = np.min((.5 - local) * scale, axis=1)
    return np.where(np.all(local <= .5, axis=1), inside, outside)


async def run_fusion_test():
    stage = omni.usd.get_context().get_stage()
    timeline = omni.timeline.get_timeline_interface()
    app = omni.kit.app.get_app()
    reports, results, original = [], [], {}
    created = False
    started = False

    def log(message):
        reports.append(str(message))
        print(message)

    async def updates(count):
        for _ in range(count):
            await app.next_update_async()

    async def wait_sim(seconds):
        start = timeline.get_current_time()
        wall = time.perf_counter()
        while timeline.is_playing():
            await app.next_update_async()
            if timeline.get_current_time() - start >= seconds:
                return
            if time.perf_counter() - wall > 40:
                raise RuntimeError('Simulation timeout')
        raise RuntimeError('Simulation interrupted')

    def matrix(path, cache):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise RuntimeError('Invalid prim: ' + path)
        return cache.GetLocalToWorldTransform(prim)

    def remove_obstacle():
        nonlocal created
        if created:
            stage.RemovePrim(OBSTACLE)
            created = False
            log('Test Obstacle: REMOVED')

    def create_obstacle(angle, distance, height):
        nonlocal created
        if stage.GetPrimAtPath(OBSTACLE).IsValid():
            raise RuntimeError('Test obstacle path already exists')
        base = matrix(BASE, UsdGeom.XformCache())
        origin = base.ExtractTranslation()
        a = np.deg2rad(angle)
        d = base.TransformDir(Gf.Vec3d(float(np.cos(a)), float(np.sin(a)), 0))
        dx, dy = np.asarray([d[0], d[1]]) / np.hypot(d[0], d[1])
        cube = UsdGeom.Cube.Define(stage, OBSTACLE)
        created = True
        cube.GetSizeAttr().Set(1.0)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        xform = UsdGeom.XformCommonAPI(cube.GetPrim())
        xform.SetTranslate(Gf.Vec3d(float(origin[0] + dx * (distance + .05)), float(origin[1] + dy * (distance + .05)), height / 2))
        xform.SetRotate(Gf.Vec3f(0, 0, float(np.degrees(np.arctan2(dy, dx)))))
        xform.SetScale(Gf.Vec3f(.1, 1, height))
        log(f'Test Obstacle: CREATED | angle={angle} | distance={distance} | height={height}')

    def read_sensor(lidar, path, cache):
        ranges = np.asarray(lidar.get_linear_depth_data(path), dtype=np.float64).copy()
        if ranges.shape != (360, 19):
            raise RuntimeError(f'Unexpected range shape: {ranges.shape}')
        raw = lidar.get_prim_data(path)
        if raw is None:
            raise RuntimeError('Prim data unavailable')
        paths = np.asarray([v.decode('utf-8', errors='replace') if isinstance(v, bytes) else str(v) for v in np.asarray(raw, dtype=object).reshape(-1)], dtype=str)
        if paths.size != ranges.size:
            raise RuntimeError('Prim count mismatch')
        r = ranges.reshape(-1, order='C')
        native = np.asarray(lidar.get_point_cloud_data(path), dtype=np.float64).copy()
        if native.size != r.size * 3 or native.ndim < 2 or native.shape[-1] != 3:
            raise RuntimeError(f'Unexpected Native XYZ shape: {native.shape}')
        native = native.reshape(-1, 3, order='C')
        excluded = path_mask(paths, ROBOT) | path_mask(paths, GROUND)
        valid = np.isfinite(r) & (r >= MIN_RANGE - 1e-6) & (r <= MAX_RANGE + 1e-6)
        known_paths = {p for p in set(paths) if p.startswith('/') and stage.GetPrimAtPath(p).IsValid()}
        known = np.array([p in known_paths for p in paths], dtype=bool)
        hit = valid & (r < MAX_RANGE - .01)
        external = hit & known & ~excluded
        unknown = hit & ~known & ~excluded
        unresolved = ~valid & ~excluded
        # Verified NATIVE_LOCAL_C convention, not polar reconstruction.
        local = native[external]
        if not np.all(np.isfinite(local)):
            raise RuntimeError('Nonfinite native obstacle coordinates')
        sensor_to_base = matrix(path, cache) * matrix(BASE, cache).GetInverse()
        xyz = transform(local, sensor_to_base)
        hit_paths = paths[external]
        planar = np.hypot(xyz[:, 0], xyz[:, 1])
        keep = (xyz[:, 2] >= MIN_HEIGHT) & (xyz[:, 2] <= MAX_HEIGHT) & (planar >= MIN_RANGE) & (planar <= MAX_RANGE)
        test = path_mask(hit_paths, OBSTACLE)
        stats = dict(raw_rays=r.size, external_hits=int(external.sum()), excluded_invalid=int((~valid & excluded).sum()), unknown_hits=int(unknown.sum()), unresolved_invalid=int(unresolved.sum()), test_hits=int(test.sum()), retained_test_hits=int((test & keep).sum()))
        return xyz[keep], hit_paths[keep], xyz[test], stats

    try:
        log('===== DUAL LIDAR FUSION V2 TEST =====')
        if not timeline.is_stopped():
            raise RuntimeError('Stop simulation first')
        if abs(UsdGeom.GetStageMetersPerUnit(stage) - 1) > 1e-6 or str(UsdGeom.GetStageUpAxis(stage)).upper() != 'Z':
            raise RuntimeError('Expected meter units and Z-up stage')
        if stage.GetPrimAtPath(OBSTACLE).IsValid():
            raise RuntimeError('Test obstacle path occupied')
        DATA.mkdir(parents=True, exist_ok=True)
        lidar = _range_sensor.acquire_lidar_sensor_interface()
        if not hasattr(lidar, 'get_point_cloud_data'):
            raise RuntimeError('Native XYZ API unavailable')
        for name, path in SENSORS.items():
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.IsActive() or prim.GetTypeName() != 'Lidar':
                raise RuntimeError('Invalid sensor: ' + path)
            if not prim.GetAttribute('highLod').Get():
                raise RuntimeError('High LOD must already be enabled: ' + path)
            attr = prim.GetAttribute('enableSemantics')
            original[name] = attr.Get()
            attr.Set(True)
        await updates(20)
        for name, angle, distance, height in CASES:
            log(f'\n===== TEST: {name} =====')
            if angle is not None:
                create_obstacle(angle, distance, height)
            await updates(15)
            timeline.play()
            started = True
            await updates(30)
            await wait_sim(2)
            valid_samples = 0
            counts, ratios, errors, nearest = [], [], [], []
            for sample in range(1, SAMPLES + 1):
                await wait_sim(.3)
                cache = UsdGeom.XformCache()
                points, paths, reference = [], [], []
                ok = True
                log(f'Sample: {sample}')
                for side, path in SENSORS.items():
                    xyz, hit_paths, test_xyz, stats = read_sensor(lidar, path, cache)
                    points.append(xyz)
                    paths.append(hit_paths)
                    reference.append(test_xyz)
                    log(f'{side}: {stats}')
                    ok &= stats['unknown_hits'] == 0 and stats['unresolved_invalid'] == 0
                xyz = np.concatenate(points)
                hit_paths = np.concatenate(paths)
                test_xyz = np.concatenate(reference)
                scan = fuse_scan(xyz)
                occupied = int(np.isfinite(scan).sum())
                counts.append(occupied)
                if angle is None:
                    ok &= occupied == 0 and len(test_xyz) == 0
                else:
                    cube = matrix(OBSTACLE, cache)
                    base_to_cube = matrix(BASE, cache) * cube.GetInverse()
                    err = surface_error(test_xyz, base_to_cube, cube)
                    ratio = float(np.mean(err <= .05)) if len(err) else 0.0
                    error = float(np.mean(err)) if len(err) else float('nan')
                    ratios.append(ratio)
                    errors.append(error)
                    test_scan = fuse_scan(xyz[path_mask(hit_paths, OBSTACLE)])
                    observed = np.isfinite(test_scan)
                    delta = (ANGLES[observed] - np.deg2rad(angle) + np.pi) % (2 * np.pi) - np.pi
                    direction_ok = bool(np.any(np.abs(delta) <= np.pi / 4))
                    n = float(np.nanmin(test_scan)) if observed.any() else float('nan')
                    nearest.append(n)
                    # Also check nearest planar distance to the known front face.
                    distance_ok = np.isfinite(n) and abs(n - distance) <= .15
                    ok &= len(test_xyz) >= 3 and ratio >= .95 and direction_ok and distance_ok
                    log(f'Geometry Match: {ratio*100:.2f}% | Mean Surface Error: {error*100:.3f} cm | Nearest: {n:.4f} m | Direction OK: {direction_ok} | Distance OK: {distance_ok}')
                valid_samples += int(ok)
                log(f'Occupied Bins: {occupied} | Sample Passed: {ok}')
                if sample == SAMPLES:
                    np.savez_compressed(DATA / (name.lower() + '.npz'), ranges=scan, angles=ANGLES, frame_id='base_link', angle_min=ANGLES[0], angle_max=ANGLES[-1], angle_increment=STEP, range_min=MIN_RANGE, range_max=MAX_RANGE)
            timeline.stop()
            started = False
            await updates(15)
            remove_obstacle()
            await updates(15)
            results.append((name, np.mean(counts), np.mean(ratios) if ratios else None, np.mean(errors) if errors else None, np.mean(nearest) if nearest else None, valid_samples))
    except Exception:
        log('\n===== ERROR =====')
        log(traceback.format_exc())
    finally:
        if started:
            timeline.stop()
            await updates(15)
        remove_obstacle()
        for name, value in original.items():
            stage.GetPrimAtPath(SENSORS[name]).GetAttribute('enableSemantics').Set(value)
            log(f'{name} Semantics Restored: {value}')
        log('\n===== FINAL SUMMARY =====')
        log(f'Completed Tests: {len(results)}/{len(CASES)}')
        for name, bins, ratio, error, near, valid in results:
            g = f'{ratio*100:.2f}%' if ratio is not None else 'N/A'
            e = f'{error*100:.3f} cm' if error is not None else 'N/A'
            n = f'{near:.3f} m' if near is not None else 'N/A'
            log(f'{name} | Bins={bins:.1f} | Geometry={g} | Error={e} | Nearest={n} | Valid={valid}/{SAMPLES} | Pass={valid == SAMPLES}')
        passed = sum(row[-1] == SAMPLES for row in results)
        log(f'Passed Tests: {passed}/{len(CASES)}')
        log('Overall Result: ' + ('PASS' if passed == len(CASES) else 'REVIEW REQUIRED'))
        REPORT.write_text('\n'.join(reports), encoding='utf-8')
        print(f'Saved to: {REPORT}')


asyncio.ensure_future(run_fusion_test())
