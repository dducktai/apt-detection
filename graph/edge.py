# edge.py

class Edge:
    def __init__(self, subject, object, operation, timestamp, ttag=None, speciality=None):
        """
        Khởi tạo một edge
        :param subject: Tên của node nguồn (process/file/network)
        :param object_: Tên của node đích (process/file/network)
        :param operation: Hành động (execve, open, connect, read, write, ...)
        :param timestamp: Thời gian xảy ra sự kiện
        :param ttag: Tag bổ sung (mặc định là None)
        :param speciality: Đặc trưng của edge (mặc định là None)
        """
        self.subject = subject  # Tên của node bắt đầu
        self.object = object   # Tên của node kết thúc
        self.operation = operation  # Hành động
        self.timestamp = timestamp  # Thời gian sự kiện
        self.ttag = ttag  # Chưa sử dụng, để mặc định là None
        self.speciality = speciality  # Đặc trưng của edge

    def to_dict(self):
        return {
            "subject": self.subject,
            "object": self.object,
            "operation": self.operation,
            "timestamp": self.timestamp,
            "ttag": self.ttag,
            "speciality": self.speciality
        }