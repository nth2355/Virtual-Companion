# Virtual Companion

Virtual Companion là dự án người ảo hội thoại hai chiều bằng giọng nói, được tổ chức theo kiến trúc module hóa để dễ mở rộng, bảo trì và kiểm thử độc lập.

## Phạm vi Phase 1

Mục tiêu Phase 1 là xây dựng luồng hội thoại giọng nói cơ bản: thu âm, nhận diện hoạt động giọng nói, chuyển giọng nói thành văn bản, tạo phản hồi hội thoại, tổng hợp giọng nói và phát âm thanh; cùng quản lý trạng thái, lượt nói, ngữ cảnh và tính cách cơ bản.

Ở bước khởi tạo này, dự án chỉ có bộ khung thư mục và tài liệu. Các file Python chỉ chứa docstring; chưa có chức năng chạy được, kết nối API, provider hoặc model được chọn. Phạm vi triển khai bộ nhớ dài hạn và cơ chế lưu trữ sẽ được quyết định sau; việc có sẵn module không đồng nghĩa tính năng đã được triển khai.

## Các module chính

| Module | Trách nhiệm |
| --- | --- |
| app | Điểm khởi động và lắp ghép các thành phần ứng dụng. |
| core | Điều phối luồng xử lý và quản lý trạng thái. |
| voice | Thu/phát âm thanh, VAD, điều phối STT và TTS. |
| conversation | Tạo phản hồi, quản lý ngữ cảnh và xây dựng prompt. |
| personality | Hồ sơ tính cách và quy tắc hành vi hội thoại. |
| memory | Điều phối bộ nhớ ngắn hạn, dài hạn và ranh giới lưu trữ. |
| interaction | Quản lý lượt nói và điều kiện kích hoạt hội thoại. |
| providers | Adapter cho các dịch vụ LLM, STT và TTS bên ngoài. |
| config | Cấu hình ứng dụng và giá trị mặc định không nhạy cảm. |
| shared | Interface, schema, enum, hằng số, ngoại lệ và tiện ích dùng chung. |
| tests/unit | Nơi đặt kiểm thử độc lập cho từng thành phần. |
| tests/integration | Nơi đặt kiểm thử tương tác giữa các thành phần. |
| data | Dữ liệu runtime, không đưa vào Git ngoại trừ .gitkeep. |
| logs | Log runtime, không đưa vào Git ngoại trừ .gitkeep. |

## Nguyên tắc kiến trúc

- Mỗi module, class và function có một trách nhiệm rõ ràng.
- Logic dùng lại được tách thành thành phần phù hợp, tránh lặp.
- Tách business logic, cấu hình, dữ liệu và dịch vụ bên ngoài.
- Thành phần cấp cao phụ thuộc vào abstraction trong shared/interfaces.py; adapter trong providers hiện thực các hợp đồng này khi được triển khai.
- Các thành phần dùng chung không phụ thuộc ngược vào module cấp cao, tránh import vòng.
- Không hard-code API key, tên model hoặc đường dẫn tuyệt đối.

## Cấu hình và trạng thái khởi tạo

.env.example liệt kê các biến cấu hình dự kiến, sử dụng đường dẫn tương đối và để trống provider, model, API key. Chưa có logic tự động đọc các biến này. Không đưa thông tin bí mật vào mã nguồn.

pyproject.toml chỉ khai báo metadata tối thiểu và danh sách dependencies rỗng. Chưa tạo virtual environment, cài thư viện, lựa chọn công nghệ STT/TTS/LLM hoặc cấu hình công cụ kiểm thử. tests/unit và tests/integration hiện là thư mục trống.