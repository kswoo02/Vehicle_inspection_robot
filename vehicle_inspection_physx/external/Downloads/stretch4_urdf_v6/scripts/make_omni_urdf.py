# 원본 stretch4_sg4.urdf 에 옴니휠 롤러를 붙여 stretch4_sg4_omni.urdf 를 만든다.
#
# 원본 문제: wheel_0/1/2_link 의 충돌 형상이 롤러 없는 통짜 원판(반지름 0.1 m, 폭 0.052 m)이라
#            바퀴 굴림 방향(접선)으로만 힘이 나고, 바퀴 축 방향으로는 미끄러지지 않는다 -> 옆걸음/제자리 회전 불가.
# 해결: 바퀴 링크에서 충돌 형상을 빼고(시각 메시는 유지), 2열 x 8개 = 16개 롤러를 바퀴마다 붙인다.
#       롤러는 구(sphere) 충돌 형상 + 바퀴 접선 방향 축의 continuous 관절(구동 없음, 자유 회전).
#       두 열을 22.5도 엇갈려 놓아 바닥과 닿는 높이 변화가 약 1.4 mm 이하.
#
# 쓰는 법: python3 make_omni_urdf.py [입력.urdf] [출력.urdf]

import math, os, sys
import xml.etree.ElementTree as ET

here = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "urdf", "stretch4_sg4.urdf")
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "urdf", "stretch4_sg4_omni.urdf")

WHEEL_R = 0.100          # 바퀴 반지름 (STL 측정값)
ROLLER_R = 0.025         # 롤러 구 반지름
ROLLER_C = WHEEL_R - ROLLER_R   # 롤러 중심의 바퀴 축으로부터 거리
N_PER_ROW = 8
ROW_Z = (-0.012, 0.012)  # 바퀴 축(z) 방향 두 열의 위치
ROLLER_M = 0.10          # 롤러 질량 [kg] (바퀴 6.07 kg 에서 빼서 총질량 유지)
WHEELS = ("wheel_0", "wheel_1", "wheel_2")

tree = ET.parse(src)
root = tree.getroot()
links = {l.get("name"): l for l in root.findall("link")}

# 0) 질량 보정: <inertial> 이 없는 링크(센서·광학 프레임 23개)는 Isaac Sim URDF importer 가 1.0 kg 을 넣는다.
#    그러면 총질량 58.6 -> 81.6 kg, 그리퍼 끝에 가짜 4 kg 이 붙는다. 0.001 kg 을 명시해 막는다.
fixed_mass = []
for l in root.findall("link"):
    if l.find("inertial") is None:
        ine = ET.SubElement(l, "inertial")
        ET.SubElement(ine, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ine, "mass", value="0.001")
        ET.SubElement(ine, "inertia", ixx="1e-9", iyy="1e-9", izz="1e-9", ixy="0", ixz="0", iyz="0")
        fixed_mass.append(l.get("name"))
print(f"질량 보정: inertial 없는 링크 {len(fixed_mass)}개에 0.001 kg")

n_roll = N_PER_ROW * len(ROW_Z)
I_s = 0.4 * ROLLER_M * ROLLER_R ** 2      # 구의 관성
added = 0
for w in WHEELS:
    wl = links[w + "_link"]
    # 1) 바퀴 충돌 형상 제거 (시각 메시 유지)
    for c in wl.findall("collision"):
        wl.remove(c)
    # 2) 바퀴 질량에서 롤러 질량만큼 뺀다
    m = wl.find("inertial/mass")
    m.set("value", f"{float(m.get('value')) - n_roll * ROLLER_M:.6f}")
    # 3) 롤러 추가. 바퀴 링크 좌표: z = 바퀴 회전축, xy = 바퀴 평면
    for row, z in enumerate(ROW_Z):
        for k in range(N_PER_ROW):
            a = 2 * math.pi * (k + 0.5 * row) / N_PER_ROW
            name = f"{w}_roller_{row}_{k}"
            L = ET.SubElement(root, "link", name=name + "_link")
            ine = ET.SubElement(L, "inertial")
            ET.SubElement(ine, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ine, "mass", value=f"{ROLLER_M}")
            ET.SubElement(ine, "inertia", ixx=f"{I_s:.3e}", iyy=f"{I_s:.3e}", izz=f"{I_s:.3e}",
                          ixy="0", ixz="0", iyz="0")
            vis = ET.SubElement(L, "visual")
            ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(vis, "geometry"), "sphere", radius=f"{ROLLER_R}")
            ET.SubElement(ET.SubElement(vis, "material", name="roller_black"), "color", rgba="0.1 0.1 0.1 1")
            col = ET.SubElement(L, "collision", name=name + "_collision")
            ET.SubElement(col, "origin", xyz="0 0 0", rpy="0 0 0")
            g = ET.SubElement(col, "geometry")
            ET.SubElement(g, "sphere", radius=f"{ROLLER_R}")
            J = ET.SubElement(root, "joint", name=name + "_joint", type="continuous")
            # 원점: 바퀴 평면 위 반지름 ROLLER_C, 각도 a.  관절 프레임을 z축 a 만큼 돌려 두면
            # 그 프레임의 y축 = 바퀴 접선 방향 -> 롤러 회전축
            ET.SubElement(J, "origin", xyz=f"{ROLLER_C*math.cos(a):.6f} {ROLLER_C*math.sin(a):.6f} {z}",
                          rpy=f"0 0 {a:.6f}")
            ET.SubElement(J, "parent", link=w + "_link")
            ET.SubElement(J, "child", link=name + "_link")
            ET.SubElement(J, "axis", xyz="0 1 0")
            ET.SubElement(J, "dynamics", damping="0.0", friction="0.0")
            added += 1

ET.indent(tree, "  ")
tree.write(dst, encoding="utf-8", xml_declaration=True)
print(f"롤러 {added}개 추가 -> {os.path.abspath(dst)}")
print(f"링크 수 {len(root.findall('link'))}, 관절 수 {len(root.findall('joint'))}")
