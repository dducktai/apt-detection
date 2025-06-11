import subprocess
import json

def check_auditd_status():
    """Kiểm tra auditd có đang chạy không"""
    status = subprocess.run(["systemctl", "is-active", "auditd"], capture_output=True, text=True)
    return status.stdout.strip() == "active"

def export_audit_log(output_file="raw_audit_log.json"):
    """Xuất log từ auditd ra file JSON với định dạng có cấu trúc"""
    try:
        print(f"[+] Đang xuất log ra {output_file}...")
        result = subprocess.run(["ausearch", "--start", "today"], capture_output=True, text=True)

        logs = []
        current_entry = {}

        for line in result.stdout.split("\n"):
            line = line.strip()

            # Bắt đầu một sự kiện mới
            if line.startswith("time->"):
                if current_entry:
                    logs.append(current_entry)
                current_entry = {"timestamp": line.split("->")[1], "data": []}

            # Nếu dòng log chứa dữ liệu, thêm vào mục data
            elif "type=" in line:
                current_entry["data"].append(line)

        if current_entry:
            logs.append(current_entry)

        with open(output_file, "w") as f:
            json.dump(logs, f, indent=4)

        print(f"[✔] Xuất log thành công! Kiểm tra file: {output_file}")
    except Exception as e:
        print(f"[✘] Lỗi khi xuất log: {e}")

if __name__ == "__main__":
    if check_auditd_status():
        export_audit_log()
    else:
        print("[✘] auditd không chạy! Hãy khởi động bằng: sudo systemctl start auditd")
