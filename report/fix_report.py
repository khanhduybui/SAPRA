import re

with open('report.tex', 'r', encoding='utf-8') as f:
    content = f.read()

# ====== STEP 1: Remove m_h from the 5-step overview ======
old = r"""Tổ hợp cuối cùng.} Dự báo tại bước $h$ là tổng có trọng số của các chuyên gia,
          được nhân với mặt nạ ban ngày: $\hat{\mathbf{y}}_h = m_h \cdot \sum_{k=1}^{K} w_{h,k} \,
          E_{h,k}$."""
new = r"""Tổ hợp cuối cùng.} Dự báo tại bước $h$ là tổng có trọng số của các chuyên gia:
          $\hat{\mathbf{y}}_h = \sum_{k=1}^{K} w_{h,k} \, E_{h,k}$."""
content = content.replace(old, new)

# ====== STEP 2: Remove entire \section{Daylight mask} block ======
# Find start and end
start_marker = r'\section{Daylight mask}'
end_marker = r'\section{Hàm mất mát huấn luyện adapter}'
start_idx = content.find(start_marker)
end_idx = content.find(end_marker)
if start_idx >= 0 and end_idx >= 0:
    content = content[:start_idx] + content[end_idx:]

# ====== STEP 3: Remove m_h from z_h vector (router input) ======
# m_h appears in the z_h definition
old = r"""            m_h,\quad
            p_{cloud},\quad"""
new = r"""            p_{cloud},\quad"""
content = content.replace(old, new)

# ====== STEP 4: Remove m_h from f_{h,k} vector (expert input) ======
old = r"""        m_h,\;
        \mathrm{GHI}_h/1000,\\"""
new = r"""        \mathrm{GHI}_h/1000,\\"""
content = content.replace(old, new)

# ====== STEP 5: Fix z_h dimension from 12 to 11 ======
content = content.replace(
    r'Một vector $\mathbf{z}_h \in \mathbb{R}^{12}$ được',
    r'Một vector $\mathbf{z}_h \in \mathbb{R}^{11}$ được')
content = content.replace(
    r'$\mathbf{W}_1 \in \mathbb{R}^{96 \times 12}$',
    r'$\mathbf{W}_1 \in \mathbb{R}^{96 \times 11}$')

# ====== STEP 6: Fix f_{h,k} dimension from 7 to 6 ======
content = content.replace(
    r'\mathbf{f}_{h,k} \in \mathbb{R}^{7}$',
    r'\mathbf{f}_{h,k} \in \mathbb{R}^{6}$')

# ====== STEP 7: Change physics prior m_h -> p_daylight ======
content = content.replace(
    r'\pi_{h,\text{đêm}} &= \alpha \cdot (1 - m_h)',
    r'\pi_{h,\text{đêm}} &= \alpha \cdot (1 - p_{daylight})')

# ====== STEP 8: Update prior explanation text ======
content = content.replace(
    r'Nếu mặt nạ ban ngày $m_h',
    r'Nếu chỉ số daylight $p_{daylight}')

# ====== STEP 9: Remove m_h from architecture figure caption ======
content = content.replace(
    r'Router chọn chế độ bằng trọng số $w_{h,k}$, còn mỗi chuyên gia quyết định mức tin vào
             backbone hay NWP bằng $\lambda_{h,k}$. Mặt nạ ban ngày $m_h$ được nhân sau cùng như một
             ràng buộc an toàn cho các bước ban đêm.',
    r'Router chọn chế độ bằng trọng số $w_{h,k}$, còn mỗi chuyên gia quyết định mức tin vào
             backbone hay NWP bằng $\lambda_{h,k}$.')

# ====== STEP 10: Remove line about m_h in expert design text ======
content = content.replace(
    r'giá trị mặt nạ ban ngày $m_h$ tại bước đó,
	    chỉ số cloud variability',
    r'chỉ số cloud variability')

# ====== STEP 11: Remove paragraph about mask in output section ======
content = content.replace(
    r'Daylight mask $m_h$ được nhân sau cùng, không phải bên trong từng chuyên gia, vì đây là ràng
	buộc vật lý toàn cục, không phụ thuộc vào chế độ. Bất kể router chọn chuyên gia nào, nếu bước $h$
	rơi vào ban đêm, dự báo cuối cùng vẫn bị kéo về gần không.',
    r'Tổ hợp có trọng số này cho phép mô hình chuyển đổi mượt giữa các chuyên gia khi điều kiện
	thời tiết thay đổi dọc theo horizon dự báo.')

# ====== STEP 12: Fix intro text mentioning mask ======
content = content.replace(
    r'và mặt nạ ban ngày, và các chỉ số vật lý.',
    r'và các chỉ số vật lý.')

# ====== STEP 13: Fix ablation table ======
content = content.replace(
    r'\item \textbf{C. Bỏ mặt nạ ban ngày}, mặt nạ được thay bằng hằng số 1.0.
    \item \textbf{D. Bỏ dữ liệu NWP đầu vào},',
    r'\item \textbf{C. Bỏ dữ liệu NWP đầu vào},')
content = content.replace(
    r'\item \textbf{E. Bỏ physics prior},',
    r'\item \textbf{D. Bỏ physics prior},')
content = content.replace(
    r'\item \textbf{F. Bỏ residual $\delta$},',
    r'\item \textbf{E. Bỏ residual $\delta$},')
content = content.replace(
    r'\item \textbf{G. Bỏ hỗn hợp chuyên gia},',
    r'\item \textbf{F. Bỏ hỗn hợp chuyên gia},')

# Fix ablation table rows
content = content.replace(
    r'C. Bỏ mặt nạ ban ngày           & 22.86 & $-$0.04 & $-$0.2\% \\',
    r'')
# Renumber variants in MAE table
content = content.replace(r'D. Bỏ dữ liệu NWP đầu vào', r'C. Bỏ dữ liệu NWP đầu vào')
content = content.replace(r'E. Bỏ physics prior', r'D. Bỏ physics prior')
content = content.replace(r'F. Bỏ residual', r'E. Bỏ residual')
content = content.replace(r'G. Bỏ hỗn hợp', r'F. Bỏ hỗn hợp')

# Same for peak table
content = content.replace(r'C. Bỏ mặt nạ ban ngày           & 53.21 & +3.69 \\', r'')

# Fix ablation interpretation text for mask
content = content.replace(
    r'\textbf{Daylight mask không còn đóng vai trò then chốt trong MAE tổng.}',
    r'\textbf{Daylight mask không còn đóng vai trò then chốt.}')

with open('report.tex', 'w', encoding='utf-8') as f:
    f.write(content)

print('Done')
