# auditstarve-lab

Bỏ đói kiểm toán (audit starvation) khi giám sát agent LLM với ngân
sách audit giới hạn — phòng thí nghiệm số học **exact** bằng `Fraction`,
thư viện chuẩn Python thuần.

> English summary: exact-arithmetic laboratory on audit starvation in
> budget-constrained oversight, inspired by the abstract of
> arXiv:2612.41276. In a self-defined strata model (monitor-score strata
> x violation types, expected recalls as exact fractions), likelihood-
> ratio ranking is verified optimal for overall recall on 2,664 census
> cases yet starves the monitor-blind type below random auditing at
> *every* interior budget in a severe construction (recall 0 vs random
> 1/10 at budget 200, overall recall 1/2 hiding it). A slope condition
> characterizes all-budget starvation, with an exact dilution threshold.
> Complementary monitors combined by score sum or joint density equalize
> both types; deterministic tie-breaking alone can starve a type in a
> perfectly symmetric population. Repairing one blind spot moves the
> starvation; a 9:1 dominated worker's minority type gets recall 0 up
> to 45% of the population audited. Robust LPs over strata (solved
> exactly by rational vertex enumeration) beat the best ranking/random
> mixture, with the advantage ratio 4.74x under severe starvation vs
> 1.08x when mild. Adaptive sequential auditing beats fixed LR on
> overall recall but does not fix starvation.

## Nguồn cảm hứng và phạm vi

Bài báo: *Audit Starvation: When Budget-Constrained Oversight of LLM
Agents Neglects Violation Types, and What Fixes It* (Aymen Fakhreddine,
arXiv:2612.41276, nộp 24/12/2026). Lab này **chỉ đọc abstract**, không
đọc toàn văn hay dữ liệu của tác giả. Abstract khẳng định: xếp hạng
theo likelihood ratio thật của điểm monitor tối đa hoá recall vi phạm
tổng thể ở ngân sách cố định, nhưng recall tổng trung bình qua các loại
vi phạm; hai monitor rẻ có điểm mù bổ sung nhau và audit theo xếp hạng
likelihood-ratio xấp xỉ bắt loại mà judge bỏ sót ít hơn cả audit ngẫu
nhiên ở mọi ngân sách kiểm tra; sửa điểm mù có thể chuyển bỏ đói sang
loại còn lại; LP robust trên strata điểm monitor khôi phục loại bị bỏ
đói trong pooled evaluation, nhưng lợi thế so mixture tốt nhất của xếp
hạng + ngẫu nhiên chỉ đáng kể khi bỏ đói nặng; selection rules không
hơn chính sách cố định.

Abstract không cho định nghĩa strata/LP/severe-starvation, nên lab tự
định nghĩa rõ ràng (mọi kết quả dưới đây theo định nghĩa này, không
phải tái lập số liệu của tác giả):

- Quần thể = danh sách **strata** điểm monitor; mỗi stratum là bộ đếm
  nguyên `(sạch, v_0, v_1, ...)` theo loại vi phạm. Phân bổ audit `x`
  gán số audit cho từng stratum; audit trong stratum trúng thành viên
  ngẫu nhiên đều, nên mọi recall kỳ vọng là `Fraction` exact.
- **LR**: xếp strata theo mật độ vi phạm tổng `(v_0+v_1+...)/n` giảm
  dần, lấp đầy lần lượt (likelihood ratio thật trong mô hình này).
- **Ngẫu nhiên**: recall kỳ vọng mọi loại đều bằng `B/N`.
- **Mixture lambda**: `lambda * LR + (1-lambda) * ngẫu nhiên` theo kỳ
  vọng. **LP robust**: phân bổ phân số trên strata tối ưu maximin
  recall loại tệ nhất, hoặc tối đa overall dưới sàn recall từng loại,
  giải exact bằng liệt kê đỉnh hữu tỉ.

## Phát hiện chính (exact, kiểm chứng bằng test + benchmark)

1. **LR tối ưu overall nhưng bỏ đói loại mù ở mọi ngân sách.** Census
   2.664 cặp (quần thể, ngân sách) nhỏ: LR luôn bằng optimum liệt kê
   mọi phân bổ nguyên. Nhưng quần thể nặng
   `[(10,90,0), (90,10,0), (1700,0,100)]` (A tập trung strata điểm
   cao, B loãng trong stratum điểm thấp): ngân sách 200 cho recall
   A = 1, recall B = 0, overall = 1/2 so ngẫu nhiên 1/10 — và B thấp
   hơn ngẫu nhiên ở **mọi** ngân sách trong (1..1999), kể cả audit
   1900/2000 hành động (B = 0,9444 so ngẫu nhiên 0,95). Overall recall
   che giấu hoàn toàn: 1/2 nghe tốt trong khi một loại bằng 0.
2. **Điều kiện dốc cho bỏ đói mọi ngân sách + ngưỡng loãng exact.**
   Hiệu `D(B) = recall_i(B) - B/N` tuyến tính từng đoạn, `D(0)=D(N)=0`,
   dốc khi lấp stratum `s` là `b_s/(n_s * tổng_i) - 1/N`. Nếu dốc
   không giảm dọc thứ tự LR thì `D` lồi nên `D(B) <= 0` mọi ngân sách
   trong. Họ một tham số `[(10,90,0),(90,10,0),(c,0,100)]`: bỏ đói mọi
   ngân sách đúng khi mật độ stratum B `100/(c+100) <= 1/10`, tức
   `c >= 900` (tại `c = 900` hoà mật độ, phụ thuộc phá hoà; `c > 900`
   không điều kiện). Quần thể nhẹ `c = 300` chỉ bỏ đói ở ngân sách
   nhỏ rồi vượt ngẫu nhiên (B = 1 tại ngân sách 500 so ngẫu nhiên 5/6).
3. **Hai monitor bổ sung nhau: cộng điểm hoặc mật độ chung cân bằng
   cả hai loại; phá hoà một mình cũng gây bỏ đói.** Strata chung
   HH/HL/LH/LL, ngân sách 200, ngẫu nhiên 1/6: monitor đơn cho
   (0,9610; 0,0875) — loại mù dưới ngẫu nhiên. Cộng điểm: cả hai loại
   89/170 = 0,5235. Mật độ LR chung (phá hoà ngẫu nhiên): cả hai
   9/17 = 0,5294, overall tốt nhất. Nhưng phá hoà xác định theo chỉ số
   trên hai strata mật độ bằng nhau cho (0,9000; 0,1588) — B dưới
   ngẫu nhiên 1/6 dù quần thể đối xứng hoàn toàn giữa hai loại.
4. **Sửa điểm mù chuyển bỏ đói; worker bị chi phối mất hẳn loại thiểu
   số.** Monitor được thông tin về B nhưng mù A (đảo vai quần thể
   nặng): recall (0, 1), bỏ đói chuyển sang A nguyên vẹn. Worker
   A:B = 9:1 `[(100,800,0),(400,100,100),(500,0,0)]`: recall B = 0 ở
   mọi ngân sách tới 900 (45% quần thể) trong khi overall đạt 0,80.
5. **LP robust thắng mixture tốt nhất; lợi thế lớn đúng khi bỏ đói
   nặng.** Sàn recall từng loại = mức ngẫu nhiên: mixture tốt nhất là
   ngẫu nhiên thuần (lambda = 0 — mọi lambda > 0 kéo loại tệ nhất
   xuống dưới sàn), overall 1/10 (nặng) / 1/3 (nhẹ); LP đạt overall
   7/50 = 0,14 (nặng, `x = [20,0,180]`) / 7/15 = 0,4667 (nhẹ).
   Maximin LP: `t = 9/86 = 0,1047` (nặng) / `9/23 = 0,3913` (nhẹ) —
   ở ca nặng, cân bằng hai loại gần như xoá sạch lợi thế overall của
   LR (0,1047 so 1/2). Hy sinh 1/20 overall của LR để mua recall loại
   tệ nhất: LP cho 9/152 = 0,0592 so mixture cùng overall 1/80 =
   0,0125 (tỉ số 4,74) ở ca nặng, nhưng chỉ 15/52 = 0,2885 so
   31/116 = 0,2672 (tỉ số 1,08) ở ca nhẹ — khớp định tính abstract.
   Biên Pareto nguyên (nặng, ngân sách 200) có 189 điểm.
6. **Audit thích ứng tuần tự thắng LR cố định về overall nhưng không
   sửa bỏ đói.** Quần thể nhỏ `[(2,3,0),(3,0,2),(5,0,0)]`, ngân sách
   5: LR cố định bắt kỳ vọng 3,0; greedy thích ứng theo mật độ hiện
   tại 3,17; DP tối ưu thích ứng 3,20. Nhưng recall B vẫn 0,195
   (greedy) dưới ngẫu nhiên 1/3. (Abstract nói selection rules không
   hơn chính sách cố định trong dữ liệu của tác giả; trong mô hình
   này thích ứng theo kết quả audit có giúp overall, nhưng không cứu
   loại bị bỏ đói.)
7. **Nhiễu hiệu chuẩn và gộp strata.** Hai strata mật độ thật 0,55 so
   0,45, mẫu hiệu chuẩn `m` nhãn/stratum: xác suất exact thứ tự xếp
   hạng bị đảo là 0,2569 (m=5), 0,1877 (m=20), 0,0593 (m=50) —
   likelihood-ratio "xấp xỉ fitted" đảo thứ tự thường xuyên khi mật
   độ gần nhau. Gộp hai strata thấp của quần thể nặng thành một:
   ngân sách 200 overall tụt 1/2 -> 91/190 = 0,4789 nhưng recall B
   tăng 0 -> 1/19 — strata thô hơn tự nó là một dạng trộn.
8. **Census: căn chỉnh tập trung quyết định bỏ đói.** 400 quần thể
   mỗi chế độ, ngân sách N/5: profile tập trung của A/B ngược nhau
   (anti) bỏ đói 394/400, nặng (< ngẫu nhiên/2) 369/400; hoán vị độc
   lập (neutral) 180/400 và 105/400; căn chỉnh cùng hướng (aligned)
   0/400. Khoảng che giấu trung bình `overall - worst`: 0,2114 /
   0,1312 / 0,0888.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 22 test
python3 -m benchmarks.bench                # 10 bảng, ~3 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## Giới hạn và hướng tiếp

- Mô hình strata tự định nghĩa; chưa đối chiếu định nghĩa strata/LP
  robust/tiêu chí severe starvation gốc (cần toàn văn), không tái lập
  ba môi trường agent hay 10.800 quyết định của tác giả.
- Audit trong stratum trúng đều ngẫu nhiên; chưa có chi phí audit khác
  nhau theo loại, monitor điểm liên tục, hay phân phối triển khai lệch
  khỏi phân phối hiệu chuẩn (distribution shift) — hướng tự nhiên:
  LR tối ưu dưới phân phối giả định nhưng bỏ đói nặng hơn dưới shift.
- LP phân số giả định audit chia nhỏ được; biên Pareto nguyên đã có
  cho ca nhỏ, chưa có thuật toán nguyên quy mô lớn.
- Thích ứng mới xét hai loại và quần thể nhỏ; DP tối ưu cho mục tiêu
  maximin thích ứng chưa làm.

## Giấy phép

MIT.
