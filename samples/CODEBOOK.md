# SỔ TAY QUY CHUẨN GÁN NHÃN ĐỐI CHỨNG (GROUND TRUTH CODEBOOK) — NHÓM 11

> **Mục tiêu:** Cung cấp khung quy chuẩn gán nhãn dữ liệu đánh giá lưu trú Airbnb độc lập, khách quan và nhất quán (Ground Truth / Gold Standard). Bộ nhãn này đóng vai trò là tập đối chứng chuẩn để kiểm thử và so sánh năng lực của mô hình Heuristic Baseline NLP và Mô hình Ngôn ngữ Lớn (Gemini LLM).  
> **Phạm vi áp dụng:** Áp dụng cho tập mẫu 100 bài đánh giá tại `samples/hand_labels.csv` và có tính tổng quát cho dữ liệu đánh giá Airbnb tại mọi thành phố.  
> **Nguyên tắc phương pháp luận:** Người gán nhãn thực hiện gán nhãn hoàn toàn độc lập dựa trên ngữ nghĩa tự nhiên và ngữ cảnh thực tế của bài đánh giá theo tiêu chuẩn ngành lưu trú (Hospitality), không phụ thuộc vào cấu trúc hay luật lập trình của bất kỳ mô hình máy học nào.

---

## 1. Danh mục Nhãn Chuẩn (Taxonomy) & Tiêu chí Quyết định

### 1.1 Cảm xúc tổng thể (`sentiment`)
Mỗi bài đánh giá chỉ được gán đúng **1 trong 3** giá trị sau (viết thường): `positive`, `mixed`, `negative`.

1. **`positive` (Tích cực):**
   * Bài viết thể hiện sự hài lòng trọn vẹn, chỉ có khen ngợi và không có phàn nàn.
   * **HOẶC Khen ngợi áp đảo (đại đa số nội dung):** Khách có thể nêu 1 góp ý nhỏ hoặc tiểu tiết không đáng kể (minor nitpick, không phải lỗi nghiêm trọng về vệ sinh hay lừa đảo) nhưng cuối bài vẫn khẳng định trải nghiệm tuyệt vời, chốt câu khuyên nên ở (*"recommend"*, *"10/10"*, *"will come back"*, *"stay again"*, *"can't go wrong"*).
   * **Sự cố nhỏ đã được khắc phục kịp thời (Resolved Minor Issue):** Sự cố phát sinh trong quá trình ở (ví dụ: hỏng thiết bị nhỏ, thiếu đồ dùng) nhưng chủ nhà/nhân viên đã xử lý, sửa chữa hoặc thay mới ngay lập tức, và khách hoàn toàn hài lòng với cách giải quyết.
   * **Phủ định điểm chê để khen (Negated Complaint):** Sử dụng cấu trúc phủ định từ tiêu cực nhằm mục đích khen ngợi (*"nothing to complain about"*, *"no issues at all"*, *"without any problems"*, *"not disappointed"*).

2. **`negative` (Tiêu cực):**
   * Bài viết chỉ có chê trách, phàn nàn và thất vọng về chuyến đi.
   * **HOẶC Chê trách áp đảo / Gặp sự cố nghiêm trọng:** Trải nghiệm bị phá hỏng do các vấn đề nghiêm trọng chưa được khắc phục (phòng bẩn thỉu, côn trùng/nấm mốc, mất an toàn, chủ nhà thô lỗ hoặc bỏ mặc không hỗ trợ). Những lời khen (nếu có chêm vào) chỉ mang tính xã giao hoặc chiếu lệ.

3. **`mixed` (Hỗn hợp / Vừa khen vừa chê):**
   * Bài viết thể hiện sự **đánh đổi thực chất (substantial trade-off)**: Vừa có điểm khen ngợi rõ rệt ở khía cạnh này, vừa có phàn nàn thực sự ở khía cạnh khác mà không bên nào lấn át hoàn toàn.
   * *Ví dụ:* Vị trí rất đẹp và chủ nhà thân thiện, nhưng phòng rất bẩn và chăn ga có mùi; hoặc căn hộ tiện nghi đầy đủ nhưng đêm quá ồn ào không thể ngủ được.

---

### 1.2 Ngôn ngữ chủ đạo (`language`)
Gán mã ISO 639-1 (chữ thường) đại diện cho **ngôn ngữ chiếm đa số nội dung** trong bài viết:
* `en`: Tiếng Anh (*the, and, was, is, very, great, clean, location...*)
* `cs`: Tiếng Séc (*byt, pobyt, čistý, lokace, hostitel, děkujeme...*)
* `de`: Tiếng Đức (*und, war, die, sehr, sauber, wohnung, lage...*)
* `es`: Tiếng Tây Ban Nha (*el, la, muy, limpio, ubicación, excelente...*)
* `fr`: Tiếng Pháp (*le, la, très, propre, appartement, accueil...*)
* `other`: Các ngôn ngữ khác (Tiếng Việt `vi`, tiếng Nhật `ja`, tiếng Trung `zh`, tiếng Hàn `ko`, tiếng Nga `ru`, tiếng Ý `it`...).

*Lưu ý:* Bỏ qua các tên riêng địa danh, tên người hoặc một cụm từ ngoại lai ngắn được chèn vào câu (ví dụ bài viết tiếng Anh có chêm một cụm thành ngữ ngắn bằng tiếng Pháp thì ngôn ngữ chủ đạo vẫn là `en`).

---

### 1.3 Khía cạnh (`aspects`)
Khía cạnh được gán là **danh sách con** của 7 khía cạnh chuẩn dưới đây. Một bài đánh giá có thể chứa từ 0 đến 7 khía cạnh.
* **Định dạng chuẩn:** Các khía cạnh được viết cách nhau bởi **dấu phẩy và một khoảng trắng** (ví dụ: `vị trí, sạch sẽ, tiện nghi`). Nếu bài viết chung chung không nhắc tới khía cạnh cụ thể nào thì để trống `""`.

#### 1. `vị trí` (Location & Accessibility)
* **Gán khi bài viết đề cập:**
  * Địa điểm, vị trí địa lý, khoảng cách tới trung tâm (*location, central, downtown, heart of the city, old town*).
  * Khả năng đi bộ, cự ly di chuyển (*walk, walking distance, minutes away, steps away, close to, near, easy to reach*).
  * Giao thông công cộng xung quanh (*metro, subway, tram, bus station, train, transit, airport*).
  * Tiện ích và môi trường lân cận (*supermarket, grocery, restaurants, cafes, bars, shops, tourist attractions, beach, sea, park*).
* **KHÔNG gán khi:**
  * Chỉ nhắc tên thành phố/quốc gia đơn thuần không kèm nhận xét về vị trí (*"We stayed in Prague"*, *"Loved our trip to Japan"*).
  * Từ `park` mang nghĩa đỗ xe (*"easy to park our car"* $\rightarrow$ thuộc `tiện nghi`).

#### 2. `sạch sẽ` (Cleanliness & Hygiene)
* **Gán khi bài viết đề cập:**
  * Độ sạch sẽ, ngăn nắp, vệ sinh phòng ốc và đồ dùng (*clean, spotless, immaculate, tidy, fresh, sanitized*).
  * Bẩn thỉu, bụi bặm, vết ố, ẩm mốc, mùi hôi, rác thải, côn trùng (*dirty, filthy, dusty, stain, odor, smell, smelly, mold, bedbugs, insects*).
* **KHÔNG gán khi:**
  * Khen căn hộ hiện đại, mới mẻ, sắp xếp đẹp mắt (*modern, new, bright, well-organized*) mà không trực tiếp nhắc tới yếu tố vệ sinh sạch/bẩn.

#### 3. `chủ nhà` (Host, Staff & Service)
* **Gán khi bài viết đề cập:**
  * Thái độ, tính cách, sự đón tiếp của chủ nhà, nhân viên lễ tân, người quản lý (*host, owner, staff, receptionist, friendly, kind, helpful, welcoming, hospitable, rude, unresponsive*).
  * Giao tiếp, trao đổi thông tin, tốc độ phản hồi tin nhắn (*communication, quick to respond, answer questions, clear instructions*).
  * Sự hỗ trợ thực tế của chủ nhà (*gave local tips, recommendations, helped with luggage, allowed early check-in, solved issues immediately*).
* **KHÔNG gán khi:**
  * Lời cảm ơn xã giao tên riêng cuối bài (*"Thanks Alex!"*, *"Thank you Maria!"*).
  * Dùng tên riêng theo dạng sở hữu cách để chỉ nơi ở (*"Alex's apartment"*, *"Maria's place"*).
  * Tự nhận phòng (self check-in) đơn thuần không có tương tác hay sự hỗ trợ nào từ chủ nhà.

#### 4. `giá trị` (Value for Money & Pricing)
* **Gán khi bài viết đề cập:**
  * Tương quan giữa chi phí bỏ ra và chất lượng nhận được (*value, good value, worth the money, price, priced, affordable, cheap, economical*).
  * Phàn nàn về giá cả quá đắt, không tương xứng (*expensive, overpriced, too costly, not worth it*).
* **KHÔNG gán khi:**
  * Nhận xét chất lượng chung chung không gắn với tiền bạc (*"worth visiting"*, *"best choice"*).
  * Chi phí dịch vụ ngoài không thuộc chỗ ở (ví dụ: giá taxi, giá vé máy bay).

#### 5. `tiện nghi` (Amenities, Furniture & Facilities)
* **Gán khi bài viết đề cập:**
  * **Trang thiết bị nội thất sinh hoạt cụ thể:**
    * Giường ngủ, đệm, chăn gối, ga trải giường (*bed, mattress, pillow, blanket, linen, sheets, sofa, couch, wardrobe*).
    * Thiết bị bếp & pha chế (*kitchen, fridge, refrigerator, stove, oven, microwave, kettle, coffee machine, dishes, pots, pans*).
    * Thiết bị phòng tắm (*bathroom, shower, bathtub, hot water, towels, hairdryer, toiletries, soap, shampoo*).
    * Thiết bị điện & tiện ích (*wifi, internet, TV, air conditioning / AC, heater, heating, washing machine, dryer, iron*).
    * Tiện ích tòa nhà/khuôn viên (*elevator, lift, balcony, terrace, patio, garden, swimming pool, gym, parking space, garage*).
  * **Nhận xét tổng quát về sự trang bị đồ dùng:** (*well-equipped, amenities, facilities, furnished, has everything you need for cooking/living*).
* **KHÔNG gán khi:**
  * Nhận xét chung chung về diện tích hoặc cảm xúc (*spacious, big, huge, cozy, comfortable, lovely flat*) mà không nhắc tới đồ đạc, trang thiết bị cụ thể.
  * Quà tặng ăn uống chào mừng nhỏ (bánh quy, chai rượu, hoa trang trí).

#### 6. `độ ồn` (Noise Level & Quietness)
* **Gán khi bài viết đề cập:**
  * Sự yên tĩnh, thanh bình của không gian sống (*quiet, peaceful, silent, calm, well soundproofed*).
  * Tiếng ồn từ môi trường xung quanh, đường phố, xe cộ, quán bar, công trường, hàng xóm (*noisy, noise, loud, street noise, traffic sound*).
* **KHÔNG gán khi:**
  * Khen kỳ nghỉ thư giãn, dễ chịu chung chung (*"relaxing stay"*) không gắn với âm thanh.

#### 7. `an toàn` (Safety & Security)
* **Gán khi bài viết đề cập:**
  * Mức độ an ninh, an toàn của căn hộ hoặc khu vực xung quanh (*safe, safety, secure, security, safe neighborhood, feel safe*).
  * Sự nguy hiểm, bất an, khu vực phức tạp (*dangerous, sketchy, unsafe, insecure, dark alley*).
  * Thiết bị an ninh (*secure lock, locked gate, security guard, security camera, alarm*).
* **KHÔNG gán khi:**
  * Hộp khóa tự nhận phòng (lockbox / keybox) thông thường không gắn với ngữ cảnh an ninh bảo mật.

---

## 2. Bảng Phân Công Gán Nhãn Tập Mẫu 100 Dòng

Tập dữ liệu kiểm thử gồm 100 bài đánh giá ngẫu nhiên tại `samples/hand_labels.csv`, được phân chia đều cho 5 thành viên gán nhãn độc lập:

| Thành viên | Dòng phân công (STT) | Phạm vi phụ trách |
|---|---|---|
| **Kiên** | Dòng **1 — 20** | 20 bài đánh giá |
| **Nam** | Dòng **21 — 40** | 20 bài đánh giá |
| **Quân** | Dòng **41 — 60** | 20 bài đánh giá |
| **Chi** | Dòng **61 — 80** | 20 bài đánh giá |
| **Phương** | Dòng **81 — 100** | 20 bài đánh giá |

---

## 3. Quy Định Cấu Trúc Dữ Liệu Lưu Trữ

File `samples/hand_labels.csv` được lưu chuẩn mã hóa **UTF-8 (hoặc UTF-8 BOM)** để tương thích tốt với Microsoft Excel và các thư viện đọc dữ liệu Python.

Thứ tự các cột bắt buộc:
`stt` $\rightarrow$ `assigned_to` $\rightarrow$ `sentiment` $\rightarrow$ `aspects` $\rightarrow$ `language` $\rightarrow$ `comments` $\rightarrow$ `review_id` $\rightarrow$ `listing_id`

---

## 4. Tình Huống Biên & Ví Dụ Minh Họa Tổng Quát (Edge Cases)

| Tình huống | Câu đánh giá mẫu | Gán nhãn chuẩn | Giải thích |
|---|---|:---:|---|
| **Cảm ơn xã giao cuối bài** | *"Great location and clean room. Thanks John!"* | `vị trí, sạch sẽ` | *"Thanks John!"* chỉ là lời chào xã giao, không có thông tin đánh giá thái độ/dịch vụ của host $\rightarrow$ **Không gán `chủ nhà`**. |
| **Cảm ơn vì sự hỗ trợ thực tế** | *"John was so helpful and gave us great local tips. Thank you for your kindness!"* | `chủ nhà` | Lời khen gắn trực tiếp với sự tận tình và hỗ trợ thông tin của host $\rightarrow$ **Gán `chủ nhà`**. |
| **Khen không gian vs Tiện nghi** | *"The apartment was very cozy, spacious and nicely decorated."* | `""` *(Không gán khía cạnh nào)* | Khen cảm xúc và diện tích chung, không nhắc thiết bị hay tiện ích cụ thể $\rightarrow$ **Không gán `tiện nghi`**. |
| **Trang bị tiện nghi cụ thể** | *"The kitchen was fully equipped with coffee machine and toaster. Great shower too."* | `tiện nghi` | Đề cập rõ ràng trang thiết bị bếp, đồ gia dụng và phòng tắm $\rightarrow$ **Gán `tiện nghi`**. |
| **Sự cố nhỏ được xử lý ngay** | *"The wifi had an issue on the first day, but the host fixed it within an hour. Excellent stay, highly recommend!"* | `positive`<br>`chủ nhà, tiện nghi` | Sự cố nhỏ đã được khắc phục lập tức, khách đánh giá rất cao cách xử lý $\rightarrow$ **Gán `positive`**. |
| **Vừa khen vừa chê (Mixed)** | *"The location is unbeatable and very close to the subway, but the street below was extremely noisy all night."* | `mixed`<br>`vị trí, độ ồn` | Đánh đổi thực chất giữa vị trí thuận lợi và tiếng ồn nghiêm trọng không thể khắc phục $\rightarrow$ **Gán `mixed`**. |
| **Phủ định điểm chê để khen** | *"We had absolutely no problems with check-in and nothing to complain about."* | `positive`<br>`chủ nhà` | Cấu trúc phủ định dùng để nhấn mạnh sự suôn sẻ, hài lòng $\rightarrow$ **Gán `positive`**. |
| **An toàn & An ninh** | *"Quiet street and felt very safe walking back late at night. Building has a secure gate."* | `độ ồn, an toàn` | Đề cập trực tiếp sự an tâm, cảm giác an toàn và cổng an ninh $\rightarrow$ **Gán `an toàn`**. |
