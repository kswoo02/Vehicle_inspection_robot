"""Hesai JT128 라이다 사양 -> Isaac Sim 5.1 RTX OmniLidar 속성.

근거 (2026-11-30 확인)
- Hesai 제품 페이지 (hesaitech.com/product/JT128): 128 채널, 시야 189° x 360°, 분해능 0.4°(H) x 0.74°(V),
  거리 40 m @10% 반사율 (최대 60 m), 1,152,000 점/s (single return), Φ62.5 x 73 mm, 265 g
- Stretch 4 데이터시트 Rev5: 머리 라이다 = Hesai JT128 2개 (반구형)
- 회전 속도: 1,152,000 / (128 x 360/0.4) = 10 Hz (계산)

근사 (제조사 채널 각도 표 JT128_default_angle.csv 는 받지 못함 -> 받으면 ELEVATION_DEG 를 그 값으로 바꿀 것)
- 채널 고도: 128 x 0.74° = 94.7° 를 센서 적도 아래 4.5° 부터 극(90°) 근처까지 고르게 둔다.
  360° 회전하면 극을 넘어 양쪽으로 약 189° 가 된다 (반구형 = 회전축 방향이 센서 +Z).
- 근거리 0.1 m, 거리 정확도 2 cm, 파장 905 nm, 발사 시각 분산: 사양 미확인 (일반값)
"""
import math

CHANNELS = 128
H_RES_DEG = 0.4
V_RES_DEG = 0.74
SCAN_HZ = 10.0
FAR_M = 60.0                       # 최대 거리
RANGE_10PCT_M = 40.0               # 반사율 10% 에서 거리
NEAR_M = 0.1                       # [근사]
RANGE_ACC_M = 0.02                 # [근사]
WAVELENGTH_NM = 905.0              # [근사]
ELEV_START_DEG = -4.5              # [근사] 첫 채널 고도
ELEVATION_DEG = [round(ELEV_START_DEG + i * V_RES_DEG, 3) for i in range(CHANNELS)]
AZIMUTH_DEG = [0.0] * CHANNELS     # [근사] 채널별 방위 보정 없음
FIRES_PER_REV = int(round(360.0 / H_RES_DEG))           # 900
REPORT_RATE_HZ = int(round(FIRES_PER_REV * SCAN_HZ))   # 9000 (한 번 발사에 128 채널)
FIRE_TIME_NS = [int(i * (1e9 / REPORT_RATE_HZ) / CHANNELS) for i in range(CHANNELS)]   # [근사] 한 발사 주기 안에 고르게
POINTS_PER_SEC = CHANNELS * REPORT_RATE_HZ              # 1,152,000 (제품 페이지 값과 같아야 함)


def omni_lidar_attrs(instance="s001"):
    """OmniLidar(OmniSensorGenericLidarCoreAPI) 속성 dict. 이름은 Isaac 5.1 omni_sensors 스키마 그대로."""
    c = "omni:sensor:Core:"
    e = c + f"emitterState:{instance}:"
    return {
        c + "scanType": "ROTARY",
        c + "rotationDirection": "CW",
        c + "scanRateBaseHz": float(SCAN_HZ),
        c + "reportRateBaseHz": int(REPORT_RATE_HZ),
        c + "numberOfEmitters": int(CHANNELS),
        c + "numberOfChannels": int(CHANNELS),
        c + "nearRangeM": float(NEAR_M),
        c + "farRangeM": float(FAR_M),
        c + "minReflectance": 0.1,
        c + "minReflectionRangeM": float(RANGE_10PCT_M),
        c + "rangeAccuracyM": float(RANGE_ACC_M),
        c + "waveLengthNm": float(WAVELENGTH_NM),
        c + "maxReturns": 1,
        e + "elevationDeg": [float(v) for v in ELEVATION_DEG],
        e + "azimuthDeg": [float(v) for v in AZIMUTH_DEG],
        e + "fireTimeNs": [int(v) for v in FIRE_TIME_NS],
        e + "channelId": list(range(1, CHANNELS + 1)),
    }


def vertical_coverage_deg():
    """회전축을 지나는 단면에서 덮는 각도 (양쪽 합)."""
    span = ELEVATION_DEG[-1] - ELEVATION_DEG[0] + V_RES_DEG
    return 2 * span if ELEVATION_DEG[-1] >= 90 - V_RES_DEG else span


def ray_dirs_sensor(step=1):
    """센서 좌표 광선 방향 (N,3) - 시험·시각화용 (step: 방위 샘플 간격 배수)."""
    out = []
    for k in range(0, FIRES_PER_REV, step):
        az = math.radians(k * H_RES_DEG)
        for el in ELEVATION_DEG:
            e = math.radians(el)
            out.append((math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)))
    return out
