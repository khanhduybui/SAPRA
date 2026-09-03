# Ke hoach chinh sua slide Method trong slide.html

## 1. Pham vi chinh sua

Chi tap trung vao **method hien tai: SolarTrust-MoE**.

Khong dua them:

- Cac method khac.
- Bang so sanh voi Scalar Trust, mask-only, backbone-only.
- Ket qua ablation chi tiet.
- Cac claim dang "thang/thua" giua cac bien the.

Slide nay chi can tra loi mot cau hoi:

> SolarTrust-MoE hoat dong nhu the nao, va vi sao thiet ke nay hop ly cho bai toan du bao cong suat mat troi co NWP?

## 2. Van de cua slide hien tai

- Noi dung qua day, nhieu y canh tranh nhau.
- Chu nho, dac biet o bang va cong thuc.
- Bo cuc chua co diem neo thi giac: nguoi xem khong biet nen doc tu dau.
- Cach viet con giong log thuc nghiem hon la phan "Method" trong bao cao.
- MoE va NWP chua duoc giai thich theo mot mach ro rang:
  - Backbone lam gi?
  - NWP vao dau?
  - Router quyet dinh cai gi?
  - Moi expert du bao nhu the nao?
  - Daylight mask ap dung o buoc nao?

## 3. Nguyen tac viet lai

### 3.1. Mot slide, mot thong diep

Thong diep trung tam:

> SolarTrust-MoE la mot adapter hau nghiem dat sau backbone da huan luyen, trong do router hoc cach phan bo trong so cho bon expert regime-aware; moi expert tu hoc muc do tin backbone hay tin NWP theo tung horizon.

### 3.2. Khong nhoi ket qua vao slide Method

Slide Method chi nen co:

- So do kien truc.
- 1-2 cong thuc cot loi.
- Mo ta ngan ve 4 expert.
- 3-4 gach dau dong ve dac diem thiet ke.

Ket qua thuc nghiem nen de sang slide khac.

### 3.3. Van phong theo Report/main.tex

Dung giong van giai thich:

- "Phuong phap duoc thiet ke nhu..."
- "Cach thiet ke nay tach rieng..."
- "O moi horizon, router sinh..."
- "Moi expert khong du bao tu dau, ma..."

Tranh giong van demo:

- `G > E`
- `PASS`
- `wins`
- `absolutely essential`
- icon qua nhieu

## 4. Bo cuc de xuat cho slide Method

Dung bo cuc 2 cot, khong scroll.

```text
------------------------------------------------------------
| Title: Phuong phap de xuat: SolarTrust-MoE               |
| Subtitle: Regime-conditioned trust adapter with NWP       |
------------------------------------------------------------
|                                                            |
|  Cot trai: So do kien truc       Cot phai: Cong thuc +     |
|  lon, doc tu tren xuong          expert table + key ideas  |
|                                                            |
------------------------------------------------------------
|  Takeaway ngan o cuoi slide                               |
------------------------------------------------------------
```

### Cot trai: so do kien truc

Nen ve bang HTML/CSS don gian:

```text
SCADA history
     |
Frozen backbone
     |
y_base ------------------|
                         |--> Regime Trust MoE --> y_hat
NWP forecast ------------|
     |
NWP-to-power prior
     |
y_nwp
```

Trong hop `Regime Trust MoE`, ghi ro:

```text
Router -> w_h,k
4 experts -> E_h,k
Daylight mask -> final prediction
```

### Cot phai: cong thuc cot loi

Chi giu hai cong thuc:

```text
E_{h,k} = lambda_{h,k} y_base,h
        + (1 - lambda_{h,k}) y_nwp,h
        + delta_{h,k}

y_hat_h = m_h sum_k w_{h,k} E_{h,k}
```

Giai thich ky hieu ngay duoi cong thuc:

- `w_h,k`: trong so router cho expert k tai horizon h.
- `lambda_h,k`: muc do expert tin backbone.
- `delta_h,k`: residual correction nho.
- `m_h`: daylight mask.

## 5. Noi dung chu de xuat

### Tieu de

`Phuong phap de xuat: SolarTrust-MoE`

### Subtitle

`Adapter hau nghiem ket hop backbone SCADA voi NWP theo regime`

### Doan mo ta ngan

Co the dung nguyen doan nay trong slide:

> SolarTrust-MoE giu co dinh backbone da huan luyen va chi hoc mot tang adapter nhe o dau ra. Adapter nhan hai nguon du bao: `y_base` tu lich su SCADA va `y_nwp` tu NWP-derived power. O moi horizon, router phan bo trong so cho bon expert theo regime, trong khi tung expert hoc muc do nen tin backbone hay tin NWP.

Neu slide qua chat, rut gon thanh:

> Backbone dam nhan calibration theo nha may; NWP cung cap tin hieu thoi tiet phia truoc; router quyet dinh nguon nao dang tin cay trong tung regime.

## 6. Bang 4 expert

Bang nen ngan, font lon.

| Expert | Vai tro |
|---|---|
| Night | Giu rang buoc cong suat ban dem gan 0 |
| Ramp | Xu ly vung chuyen tiep sang/chieu |
| Clear | Khai thac radiation khi troi quang |
| Cloud | Pha tron thich nghi khi may lam NWP bat dinh |

Khong can dua so lieu router vao slide Method.

## 7. Key design points

Chi giu toi da 4 y:

- `Frozen backbone`: khong huan luyen lai model goc.
- `NWP prior`: bien du bao thoi tiet thanh tin hieu cong suat so bo.
- `Regime router`: hoc soft assignment theo horizon, khong hard switch.
- `Trust experts`: moi expert tu hoc ty le pha tron backbone/NWP.

## 8. Chuan typography

De tranh chu be:

- Title: 40-44px.
- Subtitle: 22-24px.
- Body: 20-22px.
- Formula: 21-23px.
- Expert table: toi thieu 18px.
- Footnote neu co: toi thieu 16px.

Khong nen co noi dung quan trong nao duoi 18px.

## 9. Chuan CSS/layout

De xuat sua CSS cho slide Method:

```css
.slide.method-slide {
  padding: 44px 56px;
  overflow: hidden;
}

.method-layout {
  display: grid;
  grid-template-columns: 1.05fr 0.95fr;
  gap: 28px;
  align-items: stretch;
}

.method-panel {
  border-radius: 8px;
  padding: 24px;
}

.method-formula {
  font-size: 22px;
  line-height: 1.45;
}
```

Neu noi dung khong fit, uu tien cat chu, khong giam font.

## 10. Takeaway cuoi slide

Nen co mot cau ket luan o cuoi slide:

> Diem chinh cua SolarTrust-MoE la MoE khong thay the backbone; no hoc cach tin backbone hay NWP theo tung regime va tung horizon.

Cau nay giup nguoi nghe khong hieu nham rang NWP chi la feature phu hoac MoE chi la mask.

## 11. Tieu chi hoan thanh

Slide Method sau khi sua can dat:

- Nhin vao 5 giay biet pipeline chinh.
- Doc trong 60-90 giay la hieu duoc backbone, NWP, router, expert va mask.
- Khong co bang ket qua hoac ablation lam lech trong tam.
- Khong co font quan trong duoi 18px.
- Khong can scroll o man hinh 1366x768.
- Van phong tieng Viet trang trong, giong mot phan Method trong report.
- Lam ro duoc: **MoE la co che trung tam, NWP la nguon du bao duoc tung expert hoc cach su dung**.

