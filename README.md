# Bài tập Tuần 7 (Buổi 8): Từ Hệ chuyên gia đến Học máy và Học sâu

**Môn học:** UET.AI2010 — Viện Trí tuệ nhân tạo, Trường ĐH Công nghệ  
**Nội dung:** Báo cáo kết quả thực hành phân loại hoa Iris bằng `scikit-learn` (k-NN vs. MLP) và trả lời các câu hỏi thảo luận, phân biệt phương pháp (LLO15), giải thích kiến trúc mạng nơ-ron nhân tạo (LLO16).

## Cấu trúc thư mục

- `bai_tap_iris_knn_mlp.py` — Mã nguồn thực hành so sánh **k-NN** và **MLP** trên bộ dữ liệu Iris (Slide 83).
- `ket_qua_so_sanh_iris.png` — Biểu đồ so sánh độ chính xác (Test & 5-Fold CV) và ma trận nhầm lẫn.
- `BAI_TAP_WEEK7.md` — Bản lưu chi tiết lời giải bài tập tuần 7.
- `code/` — 14 tệp mã nguồn minh họa kèm theo slide (`01_linreg.py` → `14_regularization.py`).
- `data/` — Bộ dữ liệu thử nghiệm (`iris.csv`, `diem_thi.csv`, `khach_hang.csv`).
- `gen_data.py` — Script sinh dữ liệu mẫu với seed cố định.

### Cách chạy bài thực hành
```bash
pip install numpy pandas scikit-learn matplotlib
python3 bai_tap_iris_knn_mlp.py
```

---

## 1. Thảo luận (Slide 83)

### Câu 1: Khi nào nên dùng hệ chuyên gia thay vì học máy?
Nên ưu tiên **hệ chuyên gia** thay vì học máy khi bài toán thỏa mãn đồng thời hoặc phần lớn các điều kiện sau:
- **Tri thức lĩnh vực đã rõ ràng, ổn định và có thể phát biểu tường minh thành luật NẾU–THÌ**: ví dụ quy trình chẩn đoán lỗi thiết bị cố định, quy định thuế, cấu hình phần cứng, kiểm tra điều kiện nghiệp vụ.
- **Yêu cầu khả năng giải thích cao và kiểm soát hành vi chặt chẽ**: hệ chuyên gia có thể chỉ rõ chính xác chuỗi luật nào đã kích hoạt để đi tới kết luận (rất quan trọng trong y tế, pháp lý, tài chính hoặc các hệ thống có hậu quả sai sót lớn).
- **Ít hoặc không có dữ liệu gán nhãn để huấn luyện**: học máy cần tập dữ liệu đủ lớn và đại diện, trong khi hệ chuyên gia chỉ cần tri thức từ chuyên gia lĩnh vực.
- **Phạm vi bài toán hẹp và ít thay đổi**: nếu luật ít biến động thì chi phí bảo trì thủ công thấp; ngược lại, khi dữ liệu phức tạp, phi cấu trúc (ảnh, tiếng nói, ngôn ngữ tự nhiên) hoặc quy luật khó viết thành luật tường minh, học máy/học sâu sẽ phù hợp hơn.

### Câu 2: Vì sao học sâu cần rất nhiều dữ liệu và năng lực tính toán lớn?
- **Số lượng tham số cực lớn**: mạng nơ-ron nhiều lớp có từ hàng nghìn (ở bài toán nhỏ) đến hàng triệu hoặc hàng tỷ trọng số cần tối ưu.
- **Tránh quá khớp (overfitting)**: với số tham số lớn, nếu dữ liệu ít thì mô hình dễ học thuộc tập huấn luyện nhưng dự đoán kém trên dữ liệu mới. Để tự học được các biểu diễn đặc trưng tốt (ví dụ từ cạnh → nét → bộ phận → đối tượng trong ảnh), mô hình cần lượng ví dụ lớn và đa dạng.
- **Chi phí tính toán cao khi huấn luyện và suy luận**: quá trình huấn luyện lặp qua nhiều epoch với hàng loạt phép nhân ma trận lớn trong cả lan truyền tới (forward pass) và lan truyền ngược (backpropagation). Do đó cần phần cứng xử lý song song mạnh như **GPU/TPU** để rút ngắn thời gian huấn luyện, đánh đổi bằng chi phí phần cứng, điện năng và độ khó trong việc giải thích mô hình.

---

## 2. Phân biệt Hệ chuyên gia, Học máy và Học sâu (LLO15 & Slide 83)

Về mặt quan hệ bao hàm: **Học sâu (DL)** là một nhánh của **Học máy (ML)**, và **Học máy** là một nhánh của **Trí tuệ nhân tạo (AI)** (cùng với hệ chuyên gia, tìm kiếm, lập luận logic...).

| Tiêu chí | Hệ chuyên gia | Học máy (truyền thống) | Học sâu |
| :--- | :--- | :--- | :--- |
| **Cách tạo tri thức** | Con người (chuyên gia + kỹ sư tri thức) viết tường minh thành luật NẾU–THÌ | Máy tự học quy luật/tham số từ dữ liệu có cấu trúc (đặc trưng thường do người thiết kế) | Mạng nơ-ron nhiều lớp tự học biểu diễn đặc trưng phân cấp từ dữ liệu thô |
| **Nhu cầu dữ liệu** | Ít (chỉ cần tri thức chuẩn xác) | Vừa phải | Rất nhiều |
| **Khả năng giải thích** | Rõ ràng (truy vết được từng luật) | Trung bình (cây quyết định, hồi quy dễ giải thích hơn k-NN) | Khó (thường giống "hộp đen") |
| **Chi phí cập nhật** | Sửa/thêm luật thủ công, dễ mâu thuẫn khi nhiều luật | Huấn luyện lại trên dữ liệu mới | Huấn luyện lại tốn tài nguyên, cần GPU/TPU |
| **Bài toán phù hợp** | Luật ổn định, phạm vi hẹp, cần giải thích chặt | Dữ liệu dạng bảng, có nhãn (hoặc phân cụm/tăng cường) | Dữ liệu phi cấu trúc: ảnh, tiếng nói, văn bản |

---

## 3. Giải thích kiến trúc cơ bản của mạng nơ-ron nhân tạo (LLO16)

1. **Một nơ-ron nhân tạo (Artificial Neuron)**:
   - Nhận các giá trị đầu vào $x_1, x_2, \dots, x_n$, nhân với các **trọng số** học được $w_1, w_2, \dots, w_n$ và cộng thêm **độ lệch (bias)** $b$ để tạo tổng có trọng số:
     $$z = w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b$$
   - Đưa $z$ qua một **hàm kích hoạt phi tuyến** $f$ (như ReLU $\max(0, z)$, Sigmoid $\frac{1}{1 + e^{-z}}$, hoặc Tanh) để tạo đầu ra $y = f(z)$.
   - *Vai trò của hàm kích hoạt phi tuyến*: nếu không có hàm phi tuyến, việc chồng nhiều lớp chỉ tương đương một phép biến đổi tuyến tính duy nhất và không thể giải các bài toán phi tuyến như XOR.

2. **Cấu trúc các lớp trong mạng truyền thẳng (MLP - Multi-Layer Perceptron)**:
   - **Lớp đầu vào (Input Layer)**: tiếp nhận các đặc trưng của mẫu dữ liệu (ví dụ 4 số đo cánh/đài hoa của Iris, hoặc 64 điểm ảnh của bộ `digits`).
   - **Các lớp ẩn (Hidden Layers)**: gồm nhiều nơ-ron kết nối với lớp trước, giúp biến đổi dữ liệu qua nhiều mức trừu tượng (từ đặc trưng đơn giản đến phức tạp). Mạng có nhiều lớp ẩn gọi là mạng học sâu.
   - **Lớp đầu ra (Output Layer)**: đưa ra dự đoán cuối cùng (giá trị liên tục cho hồi quy; xác suất lớp qua Sigmoid/Softmax cho phân loại).

3. **Cơ chế huấn luyện (Vòng lặp học)**:
   - **Lan truyền tới (Forward Propagation)**: tính dần từ đầu vào qua các lớp ẩn đến dự đoán $\hat{y}$.
   - **Hàm mất mát (Loss Function)**: đo sai lệch giữa dự đoán $\hat{y}$ và nhãn thật $y$ (ví dụ MSE cho hồi quy, Cross-Entropy cho phân loại).
   - **Lan truyền ngược (Backpropagation)**: dùng quy tắc chuỗi tính đạo hàm (gradient) của hàm mất mát theo từng trọng số từ lớp ra ngược về lớp vào.
   - **Hạ gradient (Gradient Descent)**: cập nhật trọng số theo hướng giảm mất mát $w \leftarrow w - \eta \nabla L$ (với $\eta$ là tốc độ học) lặp qua nhiều epoch, kết hợp các kỹ thuật điều chuẩn (Weight Decay L2, Early Stopping, Dropout) để tránh quá khớp.

---

## 4. Báo cáo kết quả thực hành: Phân loại hoa Iris bằng scikit-learn (Slide 83)

### Thiết lập thực nghiệm
- **Dữ liệu**: `data/iris.csv` (150 mẫu, 4 đặc trưng: `dai_dai`, `rong_dai`, `dai_canh`, `rong_canh`; 3 lớp: `setosa`, `versicolor`, `virginica`).
- **Chia dữ liệu**: 70% huấn luyện (105 mẫu) / 30% kiểm tra (45 mẫu), `random_state=42`, `stratify=y`.
- **Tiền xử lý**: chuẩn hóa bằng `StandardScaler` chỉ `fit` trên tập huấn luyện để tránh rò rỉ dữ liệu.
- **Mô hình so sánh**:
  - `KNeighborsClassifier(n_neighbors=5)`
  - `MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)`
  - Đối chứng thêm trong kiểm tra chéo 5 phần: `DecisionTreeClassifier(max_depth=3, random_state=0)`.

### Kết quả thực nghiệm

#### a) So sánh trên tập Train / Test (70/30)

| Mô hình | Train Accuracy | Test Accuracy | Số mẫu đúng (trên 45) | Lỗi nhầm lẫn trên tập Test |
| :--- | :---: | :---: | :---: | :--- |
| **k-NN (`k=5`)** | 0.981 | 0.911 | 41 / 45 | 4 mẫu `virginica` bị nhầm sang `versicolor` |
| **MLP `(16, 8)`** | 0.990 | **0.956** | **43 / 45** | 2 mẫu `virginica` bị nhầm sang `versicolor` |

- Cả hai mô hình đều phân loại chính xác **100%** lớp `setosa` (15/15) vì `setosa` tách biệt tuyến tính rõ ràng với hai loài còn lại.
- Mọi sai sót đều rơi vào ranh giới chồng lấn giữa `versicolor` và `virginica`.

#### b) Khảo sát siêu tham số `k` của k-NN (sau chuẩn hóa)

| Giá trị `k` | 1 | 3 | 5 | 7 | 9 | 11 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train Accuracy** | 1.000 | 0.971 | 0.981 | 0.981 | 0.971 | 0.971 |
| **Test Accuracy** | 0.933 | 0.911 | 0.911 | 0.933 | **0.956** | **0.956** |

#### c) Kiểm tra chéo 5 phần (5-Fold Cross-Validation)

| Mô hình | Độ chính xác trung bình (Mean ± Std) |
| :--- | :---: |
| **k-NN (`k=5`)** | `0.960 ± 0.025` |
| **MLP `(16, 8)`** | **`0.967 ± 0.030`** |
| **Cây quyết định (`max_depth=3`)** | `0.960 ± 0.025` |

### Nhận xét
- Trên cùng một phép chia 70/30 sau chuẩn hóa `StandardScaler`, **MLP `(16, 8)`** đạt độ chính xác tập kiểm tra cao hơn (**0.956** so với **0.911** của k-NN với `k=5`), giảm một nửa số lỗi nhầm giữa `virginica` và `versicolor`.
- Khi đánh giá ổn định hơn bằng **5-fold Cross-Validation**, khoảng cách giữa **MLP (0.967)** và **k-NN (0.960)** là rất nhỏ (chỉ 0.007, nằm trong độ lệch chuẩn ~0.03). Đồng thời, khi điều chỉnh `k=9` hoặc `k=11`, k-NN cũng đạt **0.956** trên tập test.
- Kết quả minh họa đúng nguyên tắc chọn phương pháp: với dữ liệu bảng nhỏ và ít đặc trưng như Iris, mô hình đơn giản hơn (k-NN, cây quyết định) có hiệu năng gần tương đương mạng nơ-ron nhưng nhẹ và dễ triển khai hơn; mạng nơ-ron chỉ thực sự vượt trội rõ rệt trên dữ liệu phức tạp, phi tuyến mạnh hoặc dữ liệu phi cấu trúc quy mô lớn.

![So sánh kết quả k-NN và MLP trên bộ dữ liệu Iris](ket_qua_so_sanh_iris.png)
