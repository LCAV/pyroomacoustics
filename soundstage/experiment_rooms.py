"""
5420 실측을 대신한 비교 실험.

가정 강의실 3종(rooms_assumed.json) x 벽 흡음률 3가지에서
  (a) 좌석 지점 평가로 추천, (b) 0.5 m 격자 평가로 추천,
  (c) (a)의 추천 위치를 격자로 재평가
를 field.compare_sampling()으로 계산하고 결과를 JSON으로 저장한다.
기존 모듈(recommend.py, field.py 등)은 고치지 않고 그대로 호출한다.

사용법
  python experiment_rooms.py run <방이름> <흡음률>     # 한 조건 계산 → output/experiment_rooms/<방>_<흡음률>.json
  python experiment_rooms.py sabine                   # 이론 잔향시간(Sabine)과 시뮬레이션 잔향시간 비교
  python experiment_rooms.py table                    # 저장된 결과를 표(Markdown)로 출력
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from field import compare_sampling          # noqa: E402
from room_config import load_room           # noqa: E402

ROOMS_PATH = os.path.join(HERE, "rooms_assumed.json")
OUT_DIR = os.path.join(HERE, "output", "experiment_rooms")
ROOMS = ["small", "medium", "large"]
ABSORPTIONS = [0.2, 0.3, 0.5]


def _pos(p):
    return [round(float(v), 2) for v in p]


def run(room_name, absorption):
    room = load_room(room_name, path=ROOMS_PATH)
    room = dict(room, wall_absorption=float(absorption))
    t0 = time.time()
    cmp = compare_sampling(room, top_n=5, step=0.5)
    s, g, c = cmp["seats"], cmp["grid"], cmp["cross"]
    out = {
        "room": room_name,
        "dimensions_m": room["dimensions_m"],
        "absorption": float(absorption),
        "num_seats": cmp["num_seats"],
        "num_grid_points": cmp["num_grid_points"],
        "num_candidates": s["num_candidates"],
        "seats": {
            "baseline_position": _pos(s["baseline_position"]),
            "baseline_std_db": s["baseline_std_db"],
            "best_position": _pos(s["best_position"]),
            "best_std_db": s["best_std_db"],
            "improvement_percent": s["improvement_percent"],
            "num_passed": s["num_passed"],
            "num_better_than_baseline": s["num_better_than_baseline"],
        },
        "grid": {
            "baseline_std_db": g["baseline_std_db"],
            "best_position": _pos(g["best_position"]),
            "best_std_db": g["best_std_db"],
            "improvement_percent": g["improvement_percent"],
            "num_passed": g["num_passed"],
            "num_better_than_baseline": g["num_better_than_baseline"],
        },
        "cross": {
            "position": _pos(c["position"]),
            "std_db": c["std_db"],
            "improvement_percent": c["improvement_percent"],
            "grid_rank": c["grid_rank"],
        },
        "spearman": float(cmp["spearman"]),
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"{room_name}_{absorption}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False))


def sabine(max_order=40, fs=16000):
    """방 중앙 근처 음원 1개, 마이크 1개로 RIR을 만들고 측정 잔향시간(T30 기반)을 Sabine 이론값과 비교한다."""
    import pyroomacoustics as pra
    rows = []
    # 정육면체 방은 이론식이 가정하는 확산 음장에 가까운 비교용 기준이다
    targets = [(n, load_room(n, path=ROOMS_PATH)["dimensions_m"]) for n in ROOMS]
    targets.append(("cube_reference", [6.0, 6.0, 6.0]))
    for name, dims in targets:
        for a in ABSORPTIONS:
            r = pra.ShoeBox(dims, fs=fs, materials=pra.Material(energy_absorption=a),
                            max_order=max_order)
            r.add_source([dims[0] * 0.3, dims[1] * 0.35, dims[2] * 0.6])
            r.add_microphone([dims[0] * 0.65, dims[1] * 0.7, min(1.2, dims[2] * 0.4)])
            r.compute_rir()
            theory = float(r.rt60_theory(formula="sabine"))
            eyring = float(r.rt60_theory(formula="eyring"))
            measured = float(r.measure_rt60(decay_db=30)[0, 0])
            rows.append({"room": name, "dimensions_m": dims, "absorption": a,
                         "rt60_sabine": theory, "rt60_eyring": eyring, "rt60_measured_T30": measured,
                         "diff_vs_eyring_percent": (measured - eyring) / eyring * 100,
                         "diff_vs_sabine_percent": (measured - theory) / theory * 100,
                         "max_order": max_order})
            print(json.dumps(rows[-1], ensure_ascii=False))
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "sabine.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def table():
    print("| 방 | 흡음률 | 좌석 수 | 격자 점 | 후보 | 좌석 평가 추천 | 좌석 개선율 | 격자 평가 추천 | 격자 개선율 | 좌석 추천의 격자 재평가 | Spearman |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in ROOMS:
        for a in ABSORPTIONS:
            p = os.path.join(OUT_DIR, f"{name}_{a}.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p, encoding="utf-8"))
            s, g, c = d["seats"], d["grid"], d["cross"]
            print(f"| {name} | {a} | {d['num_seats']} | {d['num_grid_points']} | {d['num_candidates']} "
                  f"| {tuple(s['best_position'])} | {s['improvement_percent']:+.1f}% "
                  f"| {tuple(g['best_position'])} | {g['improvement_percent']:+.1f}% "
                  f"| {c['improvement_percent']:+.1f}% | {d['spearman']:.2f} |")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "table"
    if cmd == "run":
        run(sys.argv[2], float(sys.argv[3]))
    elif cmd == "sabine":
        sabine()
    else:
        table()
