import asyncio, aiohttp, csv, json
from datetime import datetime, timezone
from pathlib import Path

out = Path.home() / "Downloads"
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_path = out / f"PushNav_Telemetry_{stamp}.csv"
json_path = out / f"PushNav_Telemetry_{stamp}.jsonl"

fields = [
    "timestamp_utc",
    "valid", "ra_deg", "dec_deg", "roll_deg", "matches", "prob", "solve_age_s",
    "imu_available", "altitude_relative_deg", "azimuth_relative_deg",
    "imu_roll_deg", "pitch_deg", "yaw_relative_deg", "sample_age_s",
    "yaw_drift_warning", "accel_correction_used",
    "reference_initialized", "raw_accel_g", "raw_gyro_dps",
    "sensor_mapping_status", "camera_alignment_status",
    "camera_timing_status", "celestial_propagation_enabled",
    "full_payload"
]

async def main():
    count = 0
    print("Connecting to PushNav at ws://127.0.0.1:8765/ws")
    print("Move the telescope as planned; press Ctrl+C to stop.")
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect("http://127.0.0.1:8765/ws") as ws:
            with csv_path.open("w", newline="", encoding="utf-8") as cf, \
                 json_path.open("w", encoding="utf-8") as jf:
                writer = csv.DictWriter(cf, fieldnames=fields)
                writer.writeheader()
                try:
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            if msg.type in (aiohttp.WSMsgType.CLOSED,
                                            aiohttp.WSMsgType.ERROR):
                                break
                            continue
                        try:
                            p = json.loads(msg.data)
                        except json.JSONDecodeError:
                            continue

                        pointing = p.get("pointing") or {}
                        imu = p.get("imu") or {}
                        alignment = p.get("imu_alignment") or {}

                        row = {
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            "valid": pointing.get("valid"),
                            "ra_deg": pointing.get("ra_deg"),
                            "dec_deg": pointing.get("dec_deg"),
                            "roll_deg": pointing.get("roll_deg"),
                            "matches": pointing.get("matches"),
                            "prob": pointing.get("prob"),
                            "solve_age_s": pointing.get("solve_age_s"),
                            "imu_available": imu.get("available"),
                            "altitude_relative_deg": imu.get("altitude_relative_deg"),
                            "azimuth_relative_deg": imu.get("azimuth_relative_deg"),
                            "imu_roll_deg": imu.get("roll_deg"),
                            "pitch_deg": imu.get("pitch_deg"),
                            "yaw_relative_deg": imu.get("yaw_relative_deg"),
                            "sample_age_s": imu.get("sample_age_s"),
                            "yaw_drift_warning": imu.get("yaw_drift_warning"),
                            "accel_correction_used": imu.get("accel_correction_used"),
                            "reference_initialized": imu.get("reference_initialized"),
                            "raw_accel_g": json.dumps(imu.get("raw_accel_g")),
                            "raw_gyro_dps": json.dumps(imu.get("raw_gyro_dps")),
                            "sensor_mapping_status": alignment.get("sensor_mapping_status"),
                            "camera_alignment_status": alignment.get("camera_alignment_status"),
                            "camera_timing_status": alignment.get("camera_timing_status"),
                            "celestial_propagation_enabled": alignment.get("celestial_propagation_enabled"),
                            "full_payload": json.dumps(p, separators=(",", ":"))
                        }
                        writer.writerow(row)
                        jf.write(json.dumps({
                            "timestamp_utc": row["timestamp_utc"],
                            "payload": p
                        }, separators=(",", ":")) + "\n")
                        cf.flush()
                        jf.flush()
                        count += 1
                        if count % 50 == 0:
                            print(f"{count} telemetry records | "
                                  f"RA={row['ra_deg']} DEC={row['dec_deg']} | "
                                  f"propagation={row['celestial_propagation_enabled']}")
                except KeyboardInterrupt:
                    pass
    print(f"\nRecorded {count} messages.")
    print(f"CSV:   {csv_path}")
    print(f"JSONL: {json_path}")

try:
    asyncio.run(main())
except KeyboardInterrupt:
    print("\nRecorder stopped.")
except Exception as e:
    print(f"\nRecorder error: {type(e).__name__}: {e}")
