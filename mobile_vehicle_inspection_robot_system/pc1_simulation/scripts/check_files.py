"""Static validation without importing Isaac Sim or ROS2."""
from pathlib import Path
import ast
import sys
root = Path(__file__).resolve().parents[1]
required = ['main.py', 'navigation/standalone_navigation.py', 'assets/stretch4/stretch4_dual_lidar_final.usd', 'assets/stretch4/stretch4/stretch4.usd', 'config/slam_toolbox.yaml', 'config/nav2_stretch4_v5.yaml']
required += [f'assets/stretch4/stretch4/configuration/stretch4_{name}.usd' for name in ('base','physics','robot','sensor')]
errors = [f'Missing: {p}' for p in required if not (root / p).is_file()]
files = sorted(root.rglob('*.py'))
for p in files:
    try:
        compile(p.read_bytes(), str(p), 'exec')
    except (SyntaxError, ValueError) as e:
        errors.append(str(e))
for p in (root / 'maps').glob('*.yaml'):
    for line in p.read_text().splitlines():
        if line.startswith('image:') and not (p.parent / line.split(':',1)[1].strip()).is_file():
            errors.append(f'Missing map image: {p}')
if errors:
    print('\n'.join(errors), file=sys.stderr)
    sys.exit(1)
print(f'PASS: {len(files)} Python files compiled; required USD/config/map files present.')
print('NOTE: USD reference resolution, URDF meshes and actual simulation are not validated.')
