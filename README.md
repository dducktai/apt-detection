# Detecting APT Attacks Based on Provenance Graph Analysis and Meta-Path Aggregated Graph Neural Networks

## Giới thiệu
Đây là báo cáo cuối kỳ đồ án chuyên ngành (ngành An toàn Thông tin) tại **Trường Đại học Công nghệ Thông tin – ĐHQG HCM**, Khoa Mạng Máy tính và Truyền thông.  
Đề tài tập trung vào **phát hiện tấn công APT (Advanced Persistent Threat)** dựa trên **đồ thị nguồn gốc (Provenance Graph)** và **mạng neural đồ thị tích hợp meta-path (MAGNN)**.

- **Giảng viên hướng dẫn:** ThS. Phan Thế Duy  
- **Nhóm thực hiện:**
  - Đặng Đức Tài – 22521270 – ATTT2022.2  
  - Mai Nguyễn Nam Phương – 22521164 – ATTT2022.2  

---

## Motivation
- APT là một vấn đề nghiêm trọng do tính ẩn mình, kéo dài và nguy hiểm.  
- Các cuộc tấn công APT có cấu trúc phức tạp, thay đổi chiến thuật liên tục.  
- Phương pháp rule-based truyền thống khó phát hiện.  
- Cần áp dụng **machine learning trên đồ thị không đồng nhất (Heterogeneous Provenance Graph)** để mô hình hóa hành vi phức tạp.

---

## Triển khai hệ thống

![Model Overview](images/model-view.png)
*Hình 1: Tổng quan kiến trúc hệ thống phát hiện APT*

### 1. Xây dựng đồ thị
- **Dataset:** DARPA E3 Trace (60GB).  
- **Node types:** file, process, network, memory.  
- **Edge types:** 23 loại (create, execute, read, write, connect, …).  
- **Xử lý dữ liệu:**  
  - Undersampling (chọn node 3 tầng).  
  - Oversampling với **SMOTE** để cân bằng benign/malicious.  
  - One-hot encoding + Min-max scaling.  
  - Dùng **TinyBERT** để sinh contextualized embeddings.  

### 2. Định nghĩa meta-paths
- Thu thập từ nghiên cứu trước.  
- Tìm kiếm trực tiếp từ dataset DARPA để phát hiện pattern thực tế.  

### 3. Học đặc trưng với MAGNN
- Học biểu diễn node trong EHPG.  
- Kết hợp cấu trúc và ngữ nghĩa từ nhiều meta-path.  

![Training Process](images/train-process.png)
*Hình 2: Quá trình huấn luyện mô hình MAGNN*

### 4. Tìm kiếm đường tấn công
- Dùng **BFS bidirectional** theo timestamp.  
- So khớp path với metapath định nghĩa.  
- Pattern mới chưa định nghĩa sẽ được lưu cho quản trị viên phân tích.  

---

## Kết quả thực nghiệm

![Evaluation Results](images/evaluation.png)
*Hình 3: Kết quả đánh giá hiệu năng của các phương pháp*

Hệ thống được đánh giá trên nhiều cấu hình khác nhau:

1. **MAGNN + Feature Engineering**
   - **Không metapath:** sử dụng đặc trưng thủ công (one-hot encoding, min-max scaling).  
   - **Có metapath:** bổ sung meta-path giúp tăng khả năng phân biệt hành vi bất thường.  

2. **MAGNN + TinyBERT**
   - **Không metapath:** embedding sinh từ TinyBERT, nhưng chưa khai thác được quan hệ metapath.  
   - **Có metapath:** kết hợp embedding từ TinyBERT với thông tin meta-path, đạt hiệu quả cao nhất.  

👉 Kết quả cho thấy:  
- Meta-path luôn cải thiện hiệu năng so với không dùng metapath.  
- **MAGNN + TinyBERT** đạt hiệu quả không cao do khả năng xử lý thông tin liên quan đến tấn công ở mức hạn chế.  
- Meta-path với feature engineering đạt kết quả tốt hơn nhưng phải thực hiện thủ công đối với các feature.

---

## Kết luận
- Xây dựng thành công hệ thống phát hiện APT dựa trên **HPG + MAGNN**.  
- Cải thiện khả năng phát hiện các mối đe dọa phức tạp so với phương pháp truyền thống.  
- Kết quả thử nghiệm chứng minh tính khả thi trong môi trường thực tế.  
- Xây dựng được giao diện người dùng:
![GUI Upload Interface](images/gui-upload.png)
*Hình 4: Giao diện tải lên và phân tích dữ liệu*

---

## Hướng phát triển
- Đa dạng hóa mẫu tấn công trong tập huấn luyện và kiểm thử.  
- Tích hợp **MITRE ATT&CK** để tăng ngữ nghĩa cho node tấn công.  
- Thay TinyBERT bằng **CySecBERT** để trích xuất embedding phù hợp hơn với log bảo mật.  

---

## Tài liệu tham khảo
1. H. Yue et al., *Detecting APT Attacks Using an Attack Intent-Driven and Sequence-Based Learning Approach*, Computers & Security, 2024.  
2. M. Zipperle et al., *Provenance-based Intrusion Detection Systems: A Survey*, ACM Comput. Surv., 2022.  
3. A. Mahboubi et al., *Evolving Techniques in Cyber Threat Hunting: A Systematic Review*, J. Netw. Comput. Appl., 2024.  
4. A. Aly et al., *MEGR-APT: A Memory-Efficient APT Hunting System Based on Attack Representation Learning*, IEEE TIFS, 2024.  
5. Z. Cheng et al., *KAIROS: Practical Intrusion Detection and Investigation Using Whole-system Provenance*, arXiv, 2023.  
6. Z. Jia et al., *MAGIC: Detecting Advanced Persistent Threats via Masked Graph Representation Learning*, USENIX Security, 2024.  
7. X. Fu et al., *MAGNN: Metapath Aggregated Graph Neural Network for Heterogeneous Graph Embedding*, KDD, 2020.  
8. M. Lv et al., *A Heterogeneous Graph Learning Model for Cyber-Attack Detection*, arXiv, 2021.  