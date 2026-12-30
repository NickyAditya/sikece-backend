from __future__ import annotations

import json
import math
import os
import pickle
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "face_model.pkl"
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

STUDENTS_FILE = DATA_DIR / "students.json"
ATTENDANCE_FILE = DATA_DIR / "attendance.json"
CLASSES_FILE = DATA_DIR / "classes.json"
SETTINGS_FILE = DATA_DIR / "settings.json"
HOLIDAYS_FILE = DATA_DIR / "holidays.json"
GURU_LOCATIONS_FILE = DATA_DIR / "guru_locations.json"

WIB = timezone(timedelta(hours=7))
RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.45"))

DEFAULT_SETTINGS: Dict[str, Any] = {
    "jamMasuk": "07:00",
    "toleransiMenit": 5,
    "enableCheckout": False,
    "jamPulang": "14:30",
    "kioskPin": "1234",
    "academicYear": "2026/2027",
    "semester": "Ganjil",
    "sessionLabel": "Sesi Pagi",
    "recognitionThreshold": RECOGNITION_THRESHOLD,
    "schoolLat": -6.949792172157602,
    "schoolLng": 107.58710461473395,
    "geofenceRadiusMeters": 400,
    "enforceGeofenceForGuru": True,
}

DEFAULT_CLASSES: List[Dict[str, Any]] = [
    {
        "id": "cls-xi-ipa",
        "name": "XI-IPA",
        "grade": "XI",
        "homeroomTeacher": "Ust. Hendra Wijaya, S.Si.",
        "academicYear": "2026/2027",
        "semester": "Ganjil",
    },
    {
        "id": "cls-xa",
        "name": "X-A",
        "grade": "X",
        "homeroomTeacher": "Dewi Nurhayati, S.Pd.",
        "academicYear": "2026/2027",
        "semester": "Ganjil",
    },
    {
        "id": "cls-xb",
        "name": "X-B",
        "grade": "X",
        "homeroomTeacher": "M. Ridwan Fauzi, S.Pd.I.",
        "academicYear": "2026/2027",
        "semester": "Ganjil",
    },
    {
        "id": "cls-xii-ips",
        "name": "XII-IPS",
        "grade": "XII",
        "homeroomTeacher": "Siti Rahmawati, M.Pd.",
        "academicYear": "2026/2027",
        "semester": "Ganjil",
    },
]

# Global state untuk model AI InsightFace + embeddings dari face_model.pkl
face_app: Optional[FaceAnalysis] = None
model_embeddings: Dict[str, np.ndarray] = {}
label_to_nis: Dict[str, str] = {}


def now_wib() -> datetime:
    return datetime.now(WIB)


def today_iso(offset_days: int = 0) -> str:
    return (now_wib() + timedelta(days=offset_days)).strftime("%Y-%m-%d")


def current_time_wib() -> str:
    return now_wib().strftime("%H:%M:%S")


def parse_label(raw_label: str) -> tuple[str, str]:
    """Memecah format label 'nrp_nama' (mis. '152023046_Rafi') menjadi (nis, name)."""
    text = str(raw_label).strip()
    if "_" in text:
        nis_part, name_part = text.split("_", 1)
        return nis_part.strip(), name_part.strip()
    return text, text


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


def compute_attendance_status(time_str: str, jam_masuk: str = "07:00", toleransi_menit: int = 5) -> str:
    parts = [int(x) for x in time_str.split(":")]
    hh = parts[0] if len(parts) > 0 else 0
    mm = parts[1] if len(parts) > 1 else 0
    ss = parts[2] if len(parts) > 2 else 0
    scan_secs = hh * 3600 + mm * 60 + ss

    jm_parts = [int(x) for x in jam_masuk.split(":")]
    jm_h = jm_parts[0] if len(jm_parts) > 0 else 7
    jm_m = jm_parts[1] if len(jm_parts) > 1 else 0
    limit_secs = jm_h * 3600 + jm_m * 60 + int(toleransi_menit) * 60
    return "Tepat Waktu" if scan_secs <= limit_secs else "Terlambat"


def get_attendance_summary(students: List[Dict[str, Any]], today_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    active_students = [s for s in students if s.get("active", True) is not False]
    total = len(active_students)
    record_by_nis = {r["nis"]: r for r in today_records}

    on_time = 0
    late = 0
    izin = 0
    sakit = 0
    alpa = 0

    for s in active_students:
        rec = record_by_nis.get(s["nis"])
        if not rec:
            continue
        st = rec.get("status")
        if st == "Tepat Waktu":
            on_time += 1
        elif st == "Terlambat":
            late += 1
        elif st == "Izin":
            izin += 1
        elif st == "Sakit":
            sakit += 1
        elif st == "Alpa":
            alpa += 1

    attended = on_time + late
    accounted = attended + izin + sakit + alpa
    pending = max(0, total - accounted)
    rate = 0.0 if total == 0 else round((attended / total) * 1000) / 10

    return {
        "total": total,
        "attended": attended,
        "onTime": on_time,
        "late": late,
        "izin": izin,
        "sakit": sakit,
        "alpa": alpa,
        "pending": pending,
        "rate": rate,
    }


def read_json(path: Path, default_factory):
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    initial = default_factory() if callable(default_factory) else default_factory
    write_json(path, initial)
    return initial


def load_settings() -> Dict[str, Any]:
    saved = read_json(SETTINGS_FILE, DEFAULT_SETTINGS)
    if not isinstance(saved, dict):
        saved = {}
    return {**DEFAULT_SETTINGS, **saved}


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    earth_r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(earth_r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))


def write_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def build_students_from_model() -> List[Dict[str, Any]]:
    """Membangun daftar siswa riil hanya dari key yang tersimpan di face_model.pkl."""
    today = today_iso(0)
    students: List[Dict[str, Any]] = []
    for raw_label in model_embeddings.keys():
        nis, name = parse_label(raw_label)
        students.append(
            {
                "nis": nis,
                "name": name,
                "modelLabel": raw_label,
                "gender": "L",
                "className": "XI-IPA",
                "active": True,
                "faceStatus": "registered",
                "faceSamples": {"front": None, "left": None, "right": None},
                "faceUpdatedAt": today,
                "parentPhone": "",
            }
        )
    return students


def load_face_model() -> None:
    global model_embeddings, label_to_nis
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"File model tidak ditemukan di {MODEL_PATH}")

    with MODEL_PATH.open("rb") as f:
        raw_data = pickle.load(f)

    if not isinstance(raw_data, dict):
        raise ValueError("Format face_model.pkl harus berupa dict {label: embedding}.")

    loaded: Dict[str, np.ndarray] = {}
    mapping: Dict[str, str] = {}
    for key, emb in raw_data.items():
        str_key = str(key).strip()
        loaded[str_key] = l2_normalize(emb)
        nis, _ = parse_label(str_key)
        mapping[str_key] = nis

    model_embeddings = loaded
    label_to_nis = mapping


def ensure_face_analyzer() -> FaceAnalysis:
    global face_app
    if face_app is None:
        app_inst = FaceAnalysis(
            name="buffalo_sc",
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        app_inst.prepare(ctx_id=0, det_size=(320, 320))
        face_app = app_inst
    return face_app


def sync_students_with_model() -> List[Dict[str, Any]]:
    """Memastikan seluruh identitas dari face_model.pkl tersedia di students.json tanpa data dummy."""
    if not STUDENTS_FILE.exists():
        students = build_students_from_model()
        write_json(STUDENTS_FILE, students)
        return students

    existing = read_json(STUDENTS_FILE, build_students_from_model)
    existing_nis = {s["nis"] for s in existing}
    changed = False
    for raw_label in model_embeddings.keys():
        nis, name = parse_label(raw_label)
        if nis not in existing_nis:
            existing.append(
                {
                    "nis": nis,
                    "name": name,
                    "modelLabel": raw_label,
                    "gender": "L",
                    "className": "XI-IPA",
                    "active": True,
                    "faceStatus": "registered",
                    "faceSamples": {"front": None, "left": None, "right": None},
                    "faceUpdatedAt": today_iso(0),
                    "parentPhone": "",
                }
            )
            changed = True
    if changed:
        write_json(STUDENTS_FILE, existing)
    return existing


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_face_model()
    sync_students_with_model()
    read_json(ATTENDANCE_FILE, list)
    read_json(CLASSES_FILE, DEFAULT_CLASSES)
    load_settings()
    read_json(HOLIDAYS_FILE, list)
    read_json(GURU_LOCATIONS_FILE, list)
    ensure_face_analyzer()
    yield


app = FastAPI(title="SIKECE Face Recognition API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ManualAttendancePayload(BaseModel):
    nis: str
    date: Optional[str] = None
    time: Optional[str] = None
    status: Optional[str] = None
    note: str = ""


class StudentPayload(BaseModel):
    nis: Optional[str] = None
    name: Optional[str] = None
    gender: Optional[str] = "L"
    className: Optional[str] = "XI-IPA"
    active: Optional[bool] = True
    parentPhone: Optional[str] = ""


class ClassPayload(BaseModel):
    name: Optional[str] = None
    grade: Optional[str] = "XI"
    homeroomTeacher: Optional[str] = ""
    academicYear: Optional[str] = "2026/2027"
    semester: Optional[str] = "Ganjil"


class HolidayPayload(BaseModel):
    date: str
    title: str
    category: str = "Libur Akademik"


class GpsCheckinPayload(BaseModel):
    userId: str
    username: str = ""
    name: str
    role: str = "Guru"
    position: str = ""
    assignedClasses: List[str] = ["XI-IPA"]
    lat: float
    lng: float
    accuracy: Optional[float] = None


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "face_service": face_app is not None,
        "model_loaded": len(model_embeddings) > 0,
        "registered_faces": len(model_embeddings),
        "labels": list(model_embeddings.keys()),
        "threshold": RECOGNITION_THRESHOLD,
        "latency_ms": 15,
    }


@app.get("/api/students")
def get_students():
    return sync_students_with_model()


@app.get("/api/students/{nis}")
def get_student(nis: str):
    students = sync_students_with_model()
    for s in students:
        if s["nis"] == nis:
            return s
    raise HTTPException(status_code=404, detail=f"Murid dengan NIS {nis} tidak ditemukan.")


@app.post("/api/students")
def create_student(payload: StudentPayload):
    students = sync_students_with_model()
    clean_nis = (payload.nis or "").strip()
    if not clean_nis:
        raise HTTPException(status_code=400, detail="NIS wajib diisi.")
    if any(s["nis"] == clean_nis for s in students):
        raise HTTPException(status_code=400, detail=f"NIS {clean_nis} sudah terdaftar.")
    new_student = {
        "nis": clean_nis,
        "name": (payload.name or "").strip(),
        "gender": payload.gender or "L",
        "className": payload.className or "XI-IPA",
        "active": payload.active is not False,
        "faceStatus": "registered" if clean_nis in label_to_nis.values() else "unregistered",
        "faceSamples": {"front": None, "left": None, "right": None},
        "faceUpdatedAt": None,
        "parentPhone": (payload.parentPhone or "").strip(),
    }
    students.insert(0, new_student)
    write_json(STUDENTS_FILE, students)
    return new_student


@app.put("/api/students/{nis}")
def update_student(nis: str, payload: StudentPayload):
    students = sync_students_with_model()
    for idx, s in enumerate(students):
        if s["nis"] == nis:
            updated = {
                **s,
                "name": payload.name.strip() if payload.name is not None else s["name"],
                "gender": payload.gender if payload.gender is not None else s["gender"],
                "className": payload.className if payload.className is not None else s["className"],
                "active": payload.active if payload.active is not None else s["active"],
                "parentPhone": payload.parentPhone.strip() if payload.parentPhone is not None else s.get("parentPhone", ""),
            }
            students[idx] = updated
            write_json(STUDENTS_FILE, students)
            return updated
    raise HTTPException(status_code=404, detail="Data murid tidak ditemukan.")


@app.delete("/api/students/{nis}")
def delete_student(nis: str):
    students = sync_students_with_model()
    filtered = [s for s in students if s["nis"] != nis]
    if len(filtered) == len(students):
        raise HTTPException(status_code=404, detail="Data murid tidak ditemukan.")
    write_json(STUDENTS_FILE, filtered)
    return {"success": True}


@app.get("/api/classes")
def get_classes():
    return read_json(CLASSES_FILE, DEFAULT_CLASSES)


@app.post("/api/classes")
def create_class(payload: ClassPayload):
    classes = read_json(CLASSES_FILE, DEFAULT_CLASSES)
    clean_name = (payload.name or "").strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Nama kelas wajib diisi.")
    if any(c["name"].lower() == clean_name.lower() for c in classes):
        raise HTTPException(status_code=400, detail=f"Kelas {clean_name} sudah terdaftar.")
    created = {
        "id": f"cls-{int(time.time() * 1000)}",
        "name": clean_name,
        "grade": payload.grade or "XI",
        "homeroomTeacher": (payload.homeroomTeacher or "").strip(),
        "academicYear": (payload.academicYear or "2026/2027").strip(),
        "semester": payload.semester or "Ganjil",
    }
    classes.append(created)
    write_json(CLASSES_FILE, classes)
    return created


@app.put("/api/classes/{class_id}")
def update_class(class_id: str, payload: ClassPayload):
    classes = read_json(CLASSES_FILE, DEFAULT_CLASSES)
    for idx, c in enumerate(classes):
        if c["id"] == class_id:
            updated = {
                **c,
                "name": (payload.name or c["name"]).strip(),
                "grade": payload.grade or c["grade"],
                "homeroomTeacher": payload.homeroomTeacher.strip() if payload.homeroomTeacher is not None else c["homeroomTeacher"],
                "academicYear": payload.academicYear or c["academicYear"],
                "semester": payload.semester or c["semester"],
            }
            classes[idx] = updated
            write_json(CLASSES_FILE, classes)
            return updated
    raise HTTPException(status_code=404, detail="Data kelas tidak ditemukan.")


@app.delete("/api/classes/{class_id}")
def delete_class(class_id: str):
    classes = read_json(CLASSES_FILE, DEFAULT_CLASSES)
    target = next((c for c in classes if c["id"] == class_id), None)
    if not target:
        raise HTTPException(status_code=404, detail="Kelas tidak ditemukan.")
    students = sync_students_with_model()
    if any(s["className"] == target["name"] for s in students):
        raise HTTPException(status_code=400, detail=f"Kelas {target['name']} masih memiliki murid.")
    write_json(CLASSES_FILE, [c for c in classes if c["id"] != class_id])
    return {"success": True}


@app.get("/api/attendance/today")
def get_attendance_today(class_name: Optional[str] = Query(default=None, alias="class")):
    today = today_iso(0)
    students = sync_students_with_model()
    all_records = read_json(ATTENDANCE_FILE, list)
    settings = read_json(SETTINGS_FILE, DEFAULT_SETTINGS)

    if class_name and class_name != "Semua Kelas":
        filtered_students = [s for s in students if s["className"] == class_name]
    else:
        filtered_students = students

    allowed_nis = {s["nis"] for s in filtered_students}
    today_records = sorted(
        [r for r in all_records if r["date"] == today and r["nis"] in allowed_nis],
        key=lambda r: r["time"],
        reverse=True,
    )
    recorded_nis = {r["nis"] for r in today_records}
    waiting_students = [
        s for s in filtered_students if s.get("active", True) is not False and s["nis"] not in recorded_nis
    ]

    return {
        "date": today,
        "settings": settings,
        "summary": get_attendance_summary(filtered_students, today_records),
        "records": today_records,
        "waitingStudents": waiting_students,
    }


@app.get("/api/attendance/overview")
def get_attendance_overview():
    today = today_iso(0)
    students = sync_students_with_model()
    all_records = read_json(ATTENDANCE_FILE, list)
    settings = read_json(SETTINGS_FILE, DEFAULT_SETTINGS)
    classes = read_json(CLASSES_FILE, DEFAULT_CLASSES)

    today_records = sorted(
        [r for r in all_records if r["date"] == today],
        key=lambda r: r["time"],
        reverse=True,
    )
    summary = get_attendance_summary(students, today_records)
    recorded_nis = {r["nis"] for r in today_records}
    waiting_students = [
        s for s in students if s.get("active", True) is not False and s["nis"] not in recorded_nis
    ]

    total_active = max(len([s for s in students if s.get("active", True) is not False]), 1)
    class_summaries = []
    for cls in classes:
        cls_students = [s for s in students if s.get("active", True) is not False and s["className"] == cls["name"]]
        cls_nis = {s["nis"] for s in cls_students}
        cls_today_recs = [r for r in today_records if r["nis"] in cls_nis]
        cls_sum = get_attendance_summary(cls_students, cls_today_recs)
        class_summaries.append(
            {
                "id": cls["id"],
                "className": cls["name"],
                "homeroomTeacher": cls.get("homeroomTeacher") or "—",
                "total": cls_sum["total"],
                "attended": cls_sum["attended"],
                "onTime": cls_sum["onTime"],
                "late": cls_sum["late"],
                "absentExcused": cls_sum["izin"] + cls_sum["sakit"] + cls_sum["alpa"],
                "izin": cls_sum["izin"],
                "sakit": cls_sum["sakit"],
                "alpa": cls_sum["alpa"],
                "pending": cls_sum["pending"],
                "rate": cls_sum["rate"],
            }
        )

    unregistered_face_count = sum(1 for s in students if s.get("faceStatus") != "registered")

    return {
        "date": today,
        "settings": settings,
        "summary": summary,
        "classes": classes,
        "classSummaries": class_summaries,
        "todayRecords": today_records,
        "waitingStudents": waiting_students,
        "unregisteredFaceCount": unregistered_face_count,
    }


@app.post("/api/attendance/recognize")
async def recognize_face(
    frame: UploadFile = File(...),
    role: str = Form("Admin"),
    allowedClasses: Optional[str] = Form(None),
    lat: Optional[float] = Form(None),
    lng: Optional[float] = Form(None),
):
    settings = load_settings()
    if role == "Guru" and settings.get("enforceGeofenceForGuru", True):
        school_lat = float(settings.get("schoolLat", DEFAULT_SETTINGS["schoolLat"]))
        school_lng = float(settings.get("schoolLng", DEFAULT_SETTINGS["schoolLng"]))
        radius = float(settings.get("geofenceRadiusMeters", DEFAULT_SETTINGS["geofenceRadiusMeters"]))
        if lat is None or lng is None:
            raise HTTPException(
                status_code=403,
                detail="Lokasi GPS wajib diaktifkan untuk Guru sebelum melakukan scan presensi.",
            )
        distance = haversine_meters(lat, lng, school_lat, school_lng)
        if distance > radius:
            raise HTTPException(
                status_code=403,
                detail=f"Anda berada di luar jangkauan sekolah ({int(distance)} m dari titik sekolah, batas radius {int(radius)} m).",
            )

    raw_bytes = await frame.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=400,
            detail="Frame kamera kosong. Pastikan kamera aktif sebelum memindai wajah.",
        )

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Gambar frame kamera tidak dapat didekode.")

    analyzer = ensure_face_analyzer()
    faces = analyzer.get(img)
    if not faces:
        raise HTTPException(
            status_code=400,
            detail="Wajah tidak terdeteksi di kamera. Posisikan wajah lebih jelas menghadap kamera.",
        )

    # Pilih wajah terbesar berdasarkan luas bounding box
    largest_face = max(
        faces,
        key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])),
    )
    query_emb = l2_normalize(largest_face.embedding)

    best_label = None
    best_score = -1.0
    for label, ref_emb in model_embeddings.items():
        score = float(np.dot(query_emb, ref_emb))
        if score > best_score:
            best_score = score
            best_label = label

    if best_label is None or best_score < RECOGNITION_THRESHOLD:
        raise HTTPException(
            status_code=400,
            detail=f"Wajah tidak dikenali di face_model.pkl (skor kemiripan tertinggi: {max(best_score, 0.0):.2f} < ambang {RECOGNITION_THRESHOLD:.2f}).",
        )

    nis, parsed_name = parse_label(best_label)
    students = sync_students_with_model()
    matched_student = next((s for s in students if s["nis"] == nis), None)
    if not matched_student:
        matched_student = {
            "nis": nis,
            "name": parsed_name,
            "modelLabel": best_label,
            "gender": "L",
            "className": "XI-IPA",
            "active": True,
            "faceStatus": "registered",
            "faceSamples": {"front": None, "left": None, "right": None},
            "faceUpdatedAt": today_iso(0),
            "parentPhone": "",
        }

    # Validasi ABAC cakupan kelas Guru sebelum mencatat presensi
    if role == "Guru" and allowedClasses:
        try:
            parsed_allowed = json.loads(allowedClasses)
            if (
                isinstance(parsed_allowed, list)
                and "*" not in parsed_allowed
                and matched_student.get("className") not in parsed_allowed
            ):
                raise HTTPException(
                    status_code=403,
                    detail=(
                        f"Pemindaian wajah lintas kelas ditolak (ABAC): "
                        f"murid berada di kelas {matched_student.get('className')}, "
                        f"di luar kelas ampuan Anda ({', '.join(str(c) for c in parsed_allowed)})."
                    ),
                )
        except json.JSONDecodeError:
            pass

    today = today_iso(0)
    all_records = read_json(ATTENDANCE_FILE, list)
    existing_today = next(
        (r for r in all_records if r["date"] == today and r["nis"] == matched_student["nis"]),
        None,
    )
    confidence = round(best_score, 2)

    if existing_today:
        return {
            "duplicate": True,
            "record": existing_today,
            "student": matched_student,
            "confidence": confidence,
            "label": best_label,
        }

    settings = read_json(SETTINGS_FILE, DEFAULT_SETTINGS)
    scan_time = current_time_wib()
    status = compute_attendance_status(
        scan_time,
        settings.get("jamMasuk", "07:00"),
        int(settings.get("toleransiMenit", 5)),
    )

    new_record = {
        "id": f"att-{int(time.time() * 1000)}",
        "nis": matched_student["nis"],
        "name": matched_student["name"],
        "className": matched_student["className"],
        "date": today,
        "time": scan_time,
        "method": "Face Recognition",
        "status": status,
        "note": "",
        "confidence": confidence,
    }
    all_records.insert(0, new_record)
    write_json(ATTENDANCE_FILE, all_records)

    return {
        "duplicate": False,
        "record": new_record,
        "student": matched_student,
        "confidence": confidence,
        "label": best_label,
    }


@app.post("/api/attendance/manual")
def record_manual(payload: ManualAttendancePayload):
    students = sync_students_with_model()
    student = next((s for s in students if s["nis"] == payload.nis), None)
    if not student:
        raise HTTPException(status_code=404, detail="Data murid tidak ditemukan.")

    all_records = read_json(ATTENDANCE_FILE, list)
    settings = read_json(SETTINGS_FILE, DEFAULT_SETTINGS)
    target_date = payload.date or today_iso(0)
    target_time = payload.time or current_time_wib()
    computed_status = payload.status or compute_attendance_status(
        target_time, settings.get("jamMasuk", "07:00"), int(settings.get("toleransiMenit", 5))
    )

    existing_idx = next(
        (i for i, r in enumerate(all_records) if r["nis"] == payload.nis and r["date"] == target_date),
        -1,
    )
    record = {
        "id": all_records[existing_idx]["id"] if existing_idx >= 0 else f"att-man-{int(time.time() * 1000)}",
        "nis": student["nis"],
        "name": student["name"],
        "className": student["className"],
        "date": target_date,
        "time": target_time,
        "method": "Input Manual (Admin)",
        "status": computed_status,
        "note": payload.note.strip(),
        "confidence": None,
    }
    if existing_idx >= 0:
        all_records[existing_idx] = record
    else:
        all_records.insert(0, record)
    write_json(ATTENDANCE_FILE, all_records)
    return record


@app.get("/api/attendance/history")
def get_history(
    startDate: Optional[str] = None,
    endDate: Optional[str] = None,
    className: Optional[str] = None,
    status: Optional[str] = None,
    nis: Optional[str] = None,
    query: Optional[str] = None,
):
    records = list(read_json(ATTENDANCE_FILE, list))
    if startDate:
        records = [r for r in records if r["date"] >= startDate]
    if endDate:
        records = [r for r in records if r["date"] <= endDate]
    if className and className != "Semua Kelas":
        records = [r for r in records if r["className"] == className]
    if status and status != "Semua Status":
        records = [r for r in records if r["status"] == status]
    if nis:
        records = [r for r in records if r["nis"] == nis]
    if query:
        q = query.strip().lower()
        records = [
            r
            for r in records
            if q in r["name"].lower() or q in r["nis"].lower() or q in (r.get("note") or "").lower()
        ]
    records.sort(key=lambda r: (r["date"], r["time"]), reverse=True)
    return records


@app.get("/api/attendance/recap")
def get_recap(
    className: str = "Semua Kelas",
    period: str = "bulan",
    month: str = "",
):
    students = sync_students_with_model()
    all_records = read_json(ATTENDANCE_FILE, list)

    scoped_students = (
        [s for s in students if s["className"] == className]
        if className and className != "Semua Kelas"
        else students
    )
    scoped_records = (
        [r for r in all_records if r["date"].startswith(month)]
        if period == "bulan" and month
        else all_records
    )

    unique_dates = sorted({r["date"] for r in scoped_records})
    effective_days = max(len(unique_dates), 1)

    rows = []
    for st in scoped_students:
        recs = [r for r in scoped_records if r["nis"] == st["nis"]]
        on_time = sum(1 for r in recs if r["status"] == "Tepat Waktu")
        late = sum(1 for r in recs if r["status"] == "Terlambat")
        sakit = sum(1 for r in recs if r["status"] == "Sakit")
        izin = sum(1 for r in recs if r["status"] == "Izin")
        alpa = sum(1 for r in recs if r["status"] == "Alpa")
        hadir = on_time + late
        total_recorded = max(hadir + sakit + izin + alpa, effective_days)
        pct = 0.0 if total_recorded == 0 else round((hadir / total_recorded) * 1000) / 10
        rows.append(
            {
                "nis": st["nis"],
                "name": st["name"],
                "className": st["className"],
                "gender": st.get("gender", "L"),
                "onTime": on_time,
                "late": late,
                "sakit": sakit,
                "izin": izin,
                "alpa": alpa,
                "hadir": hadir,
                "effectiveDays": effective_days,
                "percentage": pct,
            }
        )

    disciplinary_watch = sorted(
        [r for r in rows if r["late"] >= 2 or r["alpa"] >= 1],
        key=lambda r: r["alpa"] * 3 + r["late"],
        reverse=True,
    )

    return {
        "effectiveDays": effective_days,
        "dates": unique_dates,
        "rows": rows,
        "disciplinaryWatch": disciplinary_watch,
    }


@app.get("/api/settings")
def get_settings():
    return load_settings()


@app.put("/api/settings")
def update_settings(payload: Dict[str, Any]):
    current = load_settings()
    updated = {**current, **payload}
    write_json(SETTINGS_FILE, updated)
    return updated


@app.post("/api/gps/checkin")
def gps_checkin(payload: GpsCheckinPayload):
    settings = load_settings()
    school_lat = float(settings.get("schoolLat", DEFAULT_SETTINGS["schoolLat"]))
    school_lng = float(settings.get("schoolLng", DEFAULT_SETTINGS["schoolLng"]))
    radius = float(settings.get("geofenceRadiusMeters", DEFAULT_SETTINGS["geofenceRadiusMeters"]))

    distance = haversine_meters(payload.lat, payload.lng, school_lat, school_lng)
    within = distance <= radius
    timestamp_str = now_wib().strftime("%Y-%m-%d %H:%M:%S")

    entry = {
        "userId": payload.userId,
        "username": payload.username,
        "name": payload.name,
        "role": payload.role,
        "position": payload.position,
        "assignedClasses": payload.assignedClasses,
        "lat": payload.lat,
        "lng": payload.lng,
        "accuracy": payload.accuracy,
        "distanceMeters": distance,
        "withinGeofence": within,
        "updatedAt": timestamp_str,
    }

    locations = read_json(GURU_LOCATIONS_FILE, list)
    existing_idx = next((i for i, item in enumerate(locations) if item.get("userId") == payload.userId), -1)
    if existing_idx >= 0:
        locations[existing_idx] = entry
    else:
        locations.insert(0, entry)
    write_json(GURU_LOCATIONS_FILE, locations)
    return entry


@app.get("/api/gps/locations")
def get_gps_locations():
    settings = load_settings()
    school_lat = float(settings.get("schoolLat", DEFAULT_SETTINGS["schoolLat"]))
    school_lng = float(settings.get("schoolLng", DEFAULT_SETTINGS["schoolLng"]))
    radius = float(settings.get("geofenceRadiusMeters", DEFAULT_SETTINGS["geofenceRadiusMeters"]))
    enforce = bool(settings.get("enforceGeofenceForGuru", True))

    raw_locations = read_json(GURU_LOCATIONS_FILE, list)
    enriched: List[Dict[str, Any]] = []
    for item in raw_locations:
        lat = item.get("lat")
        lng = item.get("lng")
        if lat is None or lng is None:
            continue
        distance = haversine_meters(float(lat), float(lng), school_lat, school_lng)
        enriched.append(
            {
                **item,
                "distanceMeters": distance,
                "withinGeofence": distance <= radius,
            }
        )

    return {
        "geofence": {
            "schoolLat": school_lat,
            "schoolLng": school_lng,
            "geofenceRadiusMeters": int(radius),
            "enforceGeofenceForGuru": enforce,
        },
        "locations": enriched,
    }


@app.get("/api/holidays")
def get_holidays():
    items = read_json(HOLIDAYS_FILE, list)
    return sorted(items, key=lambda h: h["date"])


@app.post("/api/holidays")
def create_holiday(payload: HolidayPayload):
    items = read_json(HOLIDAYS_FILE, list)
    if any(h["date"] == payload.date for h in items):
        raise HTTPException(status_code=400, detail=f"Tanggal {payload.date} sudah tercatat.")
    created = {
        "id": f"hol-{int(time.time() * 1000)}",
        "date": payload.date,
        "title": payload.title.strip(),
        "category": payload.category,
    }
    items.append(created)
    write_json(HOLIDAYS_FILE, items)
    return created


@app.delete("/api/holidays/{holiday_id}")
def delete_holiday(holiday_id: str):
    items = read_json(HOLIDAYS_FILE, list)
    write_json(HOLIDAYS_FILE, [h for h in items if h["id"] != holiday_id])
    return {"success": True}
