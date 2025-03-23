# node.py

class Node:
    def __init__(self, node_type, name, ctag=None, ttag=None, speciality=None):
        """
        Khởi tạo một node
        :param node_type: Loại node (process, file, network)
        :param name: Tên của node
        :param ctag: Tag bổ sung (mặc định là None)
        :param ttag: Tag bổ sung (mặc định là None)
        :param speciality: Đặc trưng của node (mặc định là None)
        """
        self.node_type = node_type  # process, file, network
        self.name = name
        self.ctag = ctag  # Chưa sử dụng, để mặc định là None
        self.ttag = ttag  # Chưa sử dụng, để mặc định là None
        self.speciality = speciality  # Đặc trưng của node

    def to_dict(self):
        return {
            "node_type": self.node_type,
            "name": self.name,
            "ctag": self.ctag,
            "ttag": self.ttag,
            "speciality": self.speciality
        }
