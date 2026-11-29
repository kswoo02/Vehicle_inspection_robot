"""녹화 프레임 -> webm (VP9) 조각들. 패키지 .venv_video 의 OpenCV (setup.sh --video) 로 실행 (Isaac 파이썬에 설치 안 함)
이 OpenCV 는 비트레이트를 못 정해서 (프레임당 약 30 KB @960x270) 페이지 파일 한도(15 MB) 안으로 조각을 나눔.
실행: python -I encode_video.py <video_frames> <출력 폴더> [프레임 간격=4] [조각당 프레임=380] [폭=960]
결과: <출력 폴더>/demo_000.webm ... + parts.json [{file, t0, t1, frames}] (t 는 녹화 시작 기준 시뮬레이션 초), 재생 10 fps"""
import csv, json, os, sys
import cv2

src, outdir = sys.argv[1], sys.argv[2]
stride = int(sys.argv[3]) if len(sys.argv) > 3 else 4
per = int(sys.argv[4]) if len(sys.argv) > 4 else 380
width = int(sys.argv[5]) if len(sys.argv) > 5 else 960
rows = list(csv.DictReader(open(os.path.join(src, "index.csv"))))
t0 = float(rows[0]["t"])
rows = rows[::stride]
for f in os.listdir(outdir):
    if f.startswith("demo") and f.endswith(".webm"):
        os.remove(os.path.join(outdir, f))
first = cv2.imread(os.path.join(src, f"{int(rows[0]['frame']):05d}.jpg"))
h = int(first.shape[0] * width / first.shape[1]) // 2 * 2
parts = []
for k in range(0, len(rows), per):
    chunk = rows[k:k + per]
    name = f"demo_{len(parts):03d}.webm"
    vw = cv2.VideoWriter(os.path.join(outdir, name), cv2.VideoWriter_fourcc(*"VP90"), 10.0, (width, h))
    for r in chunk:
        img = cv2.imread(os.path.join(src, f"{int(r['frame']):05d}.jpg"))
        if img is None:
            continue
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        txt = f"t = {float(r['t']) - t0:6.1f} s"
        cv2.putText(img, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    mb = os.path.getsize(os.path.join(outdir, name)) / 1e6
    parts.append(dict(file=name, t0=round(float(chunk[0]["t"]) - t0, 2), t1=round(float(chunk[-1]["t"]) - t0, 2), frames=len(chunk), mb=round(mb, 1)))
    print("PART", parts[-1], flush=True)
json.dump(dict(parts=parts, speed=stride * 1.0, fps=10, width=width, height=h), open(os.path.join(outdir, "parts.json"), "w"))
print("ENCODED", len(parts), "parts", sum(p["mb"] for p in parts), "MB")
