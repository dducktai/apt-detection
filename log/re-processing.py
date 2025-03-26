import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom
import re

# Hàm phân tích một dòng log
def parse_line(line):
    match = re.match(r'type=(\w+) msg=audit\((.*?)\)\s*:\s*(.*)', line)
    if match:
        type_ = match.group(1)  # PROCTITLE hoặc SYSCALL
        msg = match.group(2)    # Nội dung trong audit(...)
        rest = match.group(3)   # Phần còn lại sau " : "
        return type_, msg, rest
    else:
        raise ValueError(f"Dòng không đúng định dạng: {line}")

# Hàm trích xuất timestamp và id từ msg
def parse_msg(msg):
    match = re.match(r'(\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}\.\d+):(\d+)', msg)
    if match:
        timestamp = match.group(1)  # Ngày giờ
        event_id = match.group(2)   # ID sự kiện
        return timestamp, event_id
    else:
        raise ValueError(f"Msg không đúng định dạng: {msg}")

# Hàm trích xuất giá trị proctitle
def extract_proctitle(rest):
    if rest.startswith('proctitle='):
        return rest[len('proctitle='):]  # Lấy phần sau "proctitle="
    else:
        raise ValueError(f"Proctitle không đúng định dạng: {rest}")

# Hàm phân tích các cặp key-value từ phần còn lại của SYSCALL
def parse_syscall_rest(rest):
    parts = rest.split()  # Tách theo khoảng trắng
    result = {}
    current_key = None
    current_value = []
    
    for part in parts:
        if '=' in part:
            # Nếu có key hiện tại, lưu key-value trước đó
            if current_key is not None:
                result[current_key] = ' '.join(current_value)
            # Tách key và value tại dấu "="
            key, value = part.split('=', 1)
            current_key = key
            current_value = [value]
        else:
            # Nếu không có "=", đây là phần của value hiện tại
            current_value.append(part)
    
    # Lưu key-value cuối cùng
    if current_key is not None:
        result[current_key] = ' '.join(current_value)
    
    return result

# Hàm để định dạng XML đẹp mắt
def prettify(elem):
    """Chuyển đổi ElementTree thành chuỗi XML đẹp mắt với thụt lề."""
    rough_string = ET.tostring(elem, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")

# Tạo root element cho XML
root = ET.Element("events")

# Đọc file input.txt
with open("../log/text/raw_logs.txt", "r") as f:
    block = []  # Lưu các dòng trong một khối
    for line in f:
        line = line.strip()  # Loại bỏ khoảng trắng thừa
        if line == "----":
            # Khi gặp "----" và đã có block, xử lý block đó
            if block and len(block) == 2:
                # Dòng PROCTITLE
                proctitle_line = block[0]
                # Dòng SYSCALL
                syscall_line = block[1]

                # Phân tích dòng PROCTITLE
                proctitle_type, proctitle_msg, proctitle_rest = parse_line(proctitle_line)
                # Phân tích dòng SYSCALL
                syscall_type, syscall_msg, syscall_rest = parse_line(syscall_line)

                # Trích xuất timestamp và id từ msg (chỉ cần từ một dòng vì chúng giống nhau)
                timestamp, event_id = parse_msg(proctitle_msg)

                # Trích xuất giá trị proctitle
                proctitle_value = extract_proctitle(proctitle_rest)

                # Phân tích các cặp key-value từ SYSCALL
                syscall_dict = parse_syscall_rest(syscall_rest)

                # Tạo element <event>
                event = ET.SubElement(root, "event", id=event_id, timestamp=timestamp)

                # Thêm <proctitle>
                ET.SubElement(event, "proctitle").text = proctitle_value

                # Thêm <syscall> và các phần tử con
                syscall_elem = ET.SubElement(event, "syscall")
                for key, value in syscall_dict.items():
                    ET.SubElement(syscall_elem, key).text = value

            block = []  # Reset block sau khi xử lý
        else:
            block.append(line)  # Thêm dòng vào block

# Định dạng XML đẹp mắt và ghi ra file
pretty_xml = prettify(root)
with open("../log/data/filtered_audit_logs.xml", "w", encoding="utf-8") as f:
    f.write(pretty_xml)