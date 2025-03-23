import json

SAFE_EVENT_TYPES = {"CONFIG_CHANGE", "DAEMON_START", "DAEMON_END", "SYSTEM_BOOT", "SYSTEM_SHUTDOWN"}
IGNORED_PROCESSES = {"/usr/bin/systemd", "/usr/bin/bash", "/usr/bin/cron"}

def filter_logs(input_file="raw_audit_log.json", output_file="filtered_audit_log.json"):
    """Lọc bỏ log an toàn, giảm thiểu sự kiện lặp lại và tối ưu hóa dữ liệu"""
    with open(input_file, "r") as f:
        audit_logs = json.load(f)

    filtered_logs = []
    seen_events = {}

    for entry in audit_logs:
        timestamp = entry.get("timestamp", "Unknown Time")
        new_data = []
        
        for event in entry.get("data", []):
            parts = event.split()
            event_type = next((p.split('=')[1] for p in parts if p.startswith("type=")), "UNKNOWN")
            subj = next((p.split('=')[1] for p in parts if p.startswith("pid=")), "UNKNOWN_PID")
            obj = next((p.split('=')[1] for p in parts if p.startswith("exe=")), "UNKNOWN_EXE")

            # Bỏ qua event an toàn và process không cần thiết
            if event_type in SAFE_EVENT_TYPES or obj in IGNORED_PROCESSES:
                continue

            # Loại bỏ sự kiện trùng lặp, giữ timestamp nhỏ nhất
            event_key = (subj, obj, event_type)
            if event_key in seen_events:
                if timestamp < seen_events[event_key]["timestamp"]:
                    seen_events[event_key] = {"timestamp": timestamp, "event": event}
            else:
                seen_events[event_key] = {"timestamp": timestamp, "event": event}

    # Thu thập lại các sự kiện đã chọn
    for event_data in seen_events.values():
        filtered_logs.append({"timestamp": event_data["timestamp"], "data": [event_data["event"]]})

    with open(output_file, "w") as f:
        json.dump(filtered_logs, f, indent=4)

    print(f"[✔] Lọc log hoàn tất! Đã lưu vào: {output_file}")

if __name__ == "__main__":
    filter_logs()