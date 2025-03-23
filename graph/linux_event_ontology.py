import json
import os
from node import Node
from edge import Edge

def load_audit_logs(file_path):
    """ Đọc dữ liệu audit log từ file JSON """
    with open(file_path, 'r') as f:
        return json.load(f)

def determine_speciality(node_type, attributes):
    """ Xác định speciality của node hoặc edge dựa trên quy tắc """
    if node_type == "process":
        exe = attributes.get("exe", "")
        if "/lib/" in exe or "/usr/lib/" in exe:
            return "lib_process"
        if attributes.get("uid") == 0 and not attributes.get("group"):
            return "system_process"
        if "/bin/" in exe or "/usr/bin/" in exe:
            return "programs_process"
        if attributes.get("uid") is not None:
            return "user_process"
        if "/boot/" in exe:
            return "boot_process"
        if "/sbin/" in exe or "/usr/sbin/" in exe:
            return "sbin_process"
        if "/dev/" in exe:
            return "dev_process"
        if "/etc/" in exe:
            return "etc_process"
        if "/opt/" in exe:
            return "opt_process"
        if "/usr/" in exe:
            return "usr_process"
        return "process"
    
    elif node_type == "file":
        path = attributes.get("path", "")
        if "/sbin/" in path or "/usr/sbin/" in path:
            return "sbin_file"
        if attributes.get("uid") == 0 and not attributes.get("group"):
            return "system_file"
        if attributes.get("uid"):
            try:
                uid = int(attributes["uid"])  # Chuyển uid thành số nguyên
                if uid >= 1000:
                    return "user_file"
            except ValueError:
                pass  # Bỏ qua nếu uid không thể chuyển thành số
        if "/bin/" in path or "/usr/bin/" in path: 
            return "programs_file"
        if "/boot/" in path:
            return "boot_file"
        if "/lib/" in path or "/usr/lib/" in path:
            return "lib_file"
        if "/dev/" in path:
            return "dev_file"
        if "/etc/" in path:
            return "etc_file"
        if "/var/tmp/malware" in path:
            return "combined_file"
        if "/opt/" in path:
            return "opt_file"
        if "/usr/" in path:
            return "usr_file"
        return "file"
    
    elif node_type == "network":
        saddr = attributes.get("saddr", "")
        syscall = attributes.get("syscall", "")
        if "http://" in saddr or "https://" in saddr:
            return "url"
        if any(substr in syscall for substr in ["sendto", "recvfrom"]):
            return "session"
        if any(substr in syscall for substr in ["connect", "accept"]):
            return "connection"
        return "network"
    
    elif node_type == "operation":
        syscall = attributes.get("syscall", "")
        if syscall in ["write", "pwrite64", "writev"]:
            return "write"
        if syscall in ["read", "pread64", "readv"]:
            return "read"
        if syscall in ["unlink", "unlinkat", "rmdir"]:
            return "delete"
        if syscall in ["ptrace", "execve", "execveat"]:
            return "invoke"
        if syscall in ["open", "openat", "access", "stat", "fstat", "connect", "read"]:
            return "request"
        if syscall in ["fork", "vfork", "clone"]:
            return "fork"
        if syscall in ["bind"]:
            return "bind"
        return "operation"
    
    return None

def parse_logs_to_ontology(logs):
    """ Chuyển đổi audit logs thành ontology với nodes và edges """
    nodes = {}
    edges = []
    
    for log in logs:
        if not log:
            continue
        
        subject_id = f"{log.get('pid')}_{log.get('timestamp')}"
        object_id = f"{log.get('name')}_{log.get('timestamp')}"
        operation = log.get("syscall", "unknown")
        timestamp = log.get("timestamp")
        
        if log.get("pid") and subject_id not in nodes:
            speciality = determine_speciality("process", log)
            nodes[subject_id] = Node(
                node_type="process", 
                name=subject_id,
                ctag=None, 
                ttag=None,
                speciality=speciality
            )
        
        if log.get("name") and object_id not in nodes:
            speciality = determine_speciality("file", log)
            nodes[object_id] = Node(
                node_type="file", 
                name=object_id,
                ctag=None, 
                ttag=None,
                speciality=speciality
            )
        
        if log.get("pid") and log.get("name"):
            speciality = determine_speciality("operation", log)
            edges.append(Edge(
                subject=subject_id, 
                object=object_id, 
                operation=operation, 
                timestamp=timestamp,
                speciality=speciality
            ))
    
    return list(nodes.values()), edges

def save_ontology(nodes, edges, output_path):
    """ Lưu ontology vào file JSON """
    ontology_data = {
        "nodes": [node.to_dict() for node in nodes],
        "edges": [edge.to_dict() for edge in edges]
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(ontology_data, f, indent=4)

def main():
    input_file = "../log/json/filtered_audit_logs.json"
    output_file = "../log/json/ontology_output.json"
    
    logs = load_audit_logs(input_file)
    nodes, edges = parse_logs_to_ontology(logs)
    save_ontology(nodes, edges, output_file)
    
    print(f"[✔] Ontology exported to {output_file}")

if __name__ == "__main__":
    main()
