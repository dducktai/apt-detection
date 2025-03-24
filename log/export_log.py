import subprocess
import os

def get_raw_logs(since=None, until=None, event_type=None):
    """Lấy log của Linux sử dụng ausearch của auditd"""
    command = ["ausearch"]
    
    if since:
        command += ["-ts", since]
    if until:
        command += ["-te", until]
    if event_type:
        command += ["-m", event_type]
    
    command.append("-i")  
    
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print("Lỗi khi trích xuất log:", e)
        return None

if __name__ == "__main__":
    since_input = input("Selecting 'since' value (yesterday, today, this-week, this-month, this-year or typing enter to collect all): ").strip()
    
    logs = get_raw_logs(since=since_input, event_type="SYSCALL")
    output_folder = "../log/text"
    output_file = os.path.join(output_folder, "raw_logs.txt")

    # Tạo thư mục nếu chưa tồn tại
    os.makedirs(output_folder, exist_ok=True)

    if logs:
        with open(output_file, "w", encoding="utf-8") as log_file:
            log_file.write(logs)
        print(f"[✔] Exported log successfully to {output_file}")
